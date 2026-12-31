"""Main application window with 3-region neutral dark theme layout and Phase 2 workflows."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import (
    QObject,
    QRunnable,
    QSettings,
    QSize,
    Qt,
    QThreadPool,
    QTimer,
    QUrl,
    Signal,
)
from PySide6.QtGui import (
    QDesktopServices,
    QDragEnterEvent,
    QDropEvent,
    QKeySequence,
    QShortcut,
)
from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from comix_imgedit.app.document import DocumentController
from comix_imgedit.app.krita import PieceFileWatcher, detect_krita_path, launch_krita
from comix_imgedit.contracts import (
    BatchImportReport,
    CanonicalRaster,
    CodecProtocol,
    ComixError,
    CoverageReport,
    EngineProtocol,
    ErrorCode,
    ProjectStoreProtocol,
    RectI,
    SegmentKind,
    SegmentRecord,
    SegmentState,
)
from comix_imgedit.ui.dialogs import BatchSummaryDialog, ReconstructionDialog
from comix_imgedit.ui.fog_panel import FogPanelWidget, FogReimportDialog
from comix_imgedit.ui.inspector import DeleteSegmentsDialog, InspectorWidget
from comix_imgedit.ui.obfuscate_tab import ObfuscateTabWidget
from comix_imgedit.ui.replace_review import ReplaceReviewDialog
from comix_imgedit.ui.segment_resizer import SegmentResizerWidget
from comix_imgedit.ui.tool_icons import make_tool_icon
from comix_imgedit.ui.viewport import SUPPORTED_DROP_EXTS, ViewportTool, ViewportWidget

DEFAULT_OUTPUT_DIR = Path(r"B:\Graphics\Krita\comix-edit")
_SETTINGS_ORG = "ComixFix"
_SETTINGS_APP = "ComixImgEdit"
_SETTINGS_KEY_OUTPUT_DIR = "output_dir"
_SETTINGS_KEY_OBFUSCATE_RECIPE = "obfuscate_last_recipe"


ERROR_ACTION_HINTS: dict[ErrorCode, str] = {
    ErrorCode.E_SIZE_MISMATCH: (
        "Nothing was applied. Your editor may have cropped or resized the canvas "
        "(Krita: Image -> Canvas Size)."
    ),
    ErrorCode.E_PROJECT_MISMATCH: (
        "Nothing was applied. Select the PNG exported for this segment or export a fresh piece."
    ),
    ErrorCode.E_UNKNOWN_ID: "Select an existing segment in the right inspector first.",
    ErrorCode.E_CORRUPT_FILE: "Verify the file finished saving and is an intact PNG or JPEG.",
    ErrorCode.E_BIT_DEPTH: "Save as 8-bit RGBA PNG in your editor to preserve exact values.",
    ErrorCode.E_PROFILE_MISMATCH: "Export replacement PNG with matching sRGB / ICC profile.",
    ErrorCode.E_INVALID_GEOMETRY: (
        "Enter positive coordinates inside the canvas bounds (or draw a non-empty shape)."
    ),
    ErrorCode.E_INCOMPLETE_COVERAGE: (
        "Provide missing piece PNGs or enable 'Allow incomplete' in the Reconstruction dialog."
    ),
    ErrorCode.E_SCHEMA_VERSION: (
        "Upgrade Comix ImgEdit to open projects saved with a newer manifest schema."
    ),
}

DARK_STYLESHEET = """
QMainWindow, QWidget#centralRoot {
    background: #181a1e;
    color: #e5e7eb;
}
QFrame#topToolbar {
    background: #202228;
    border-bottom: 1px solid #2e323b;
}
QFrame#secondaryToolbar {
    background: #1b1d22;
    border-bottom: 1px solid #2a2e37;
}
QFrame#leftToolRail {
    background: #1d1f24;
    border-right: 1px solid #2e323b;
}
QFrame#rightInspectorPane {
    background: #1d1f24;
    border-left: 1px solid #2e323b;
}
QPushButton {
    background: #292c34;
    color: #e5e7eb;
    border: 1px solid #383c47;
    border-radius: 5px;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 600;
}
QPushButton:hover:enabled {
    background: #333742;
    border-color: #484d5c;
}
QPushButton:disabled {
    background: #212329;
    color: #636875;
    border-color: #2b2e36;
}
QPushButton:checked {
    background: #2563eb;
    color: #ffffff;
    border-color: #3b82f6;
}
QFrame#secondaryToolbar QPushButton {
    background: #24272f;
    padding: 4px 10px;
    font-size: 11px;
}
QFrame#secondaryToolbar QPushButton:hover:enabled {
    background: #2f333e;
}
QFrame#leftToolRail QPushButton {
    padding: 5px 8px;
    font-size: 11px;
    text-align: left;
}
QPushButton#primaryOpenBtn {
    background: #2563eb;
    color: #ffffff;
    border: 1px solid #3b82f6;
    border-radius: 6px;
    padding: 10px 24px;
    font-size: 14px;
    font-weight: 600;
}
QPushButton#primaryOpenBtn:hover {
    background: #1d4ed8;
}
QSpinBox {
    background: #17191d;
    color: #f3f4f6;
    border: 1px solid #343842;
    border-radius: 4px;
    padding: 4px 6px;
    font-size: 12px;
}
QSpinBox:focus {
    border-color: #3b82f6;
}
QSpinBox:disabled {
    background: #1d1f24;
    color: #6b7280;
}
QListWidget {
    background: #16181c;
    border: 1px solid #2d3039;
    border-radius: 5px;
    outline: none;
}
QListWidget::item {
    border-radius: 4px;
}
QListWidget::item:selected {
    background: #243047;
    border: 1px solid #3b82f6;
}
QStatusBar {
    background: #1d1f24;
    color: #b8bcc6;
    border-top: 1px solid #2e323b;
    font-size: 11px;
}
QStatusBar QLabel {
    color: #b8bcc6;
    font-size: 11px;
}
"""


class ErrorBannerWidget(QFrame):
    """Inline dismissible error banner displaying error code, cause, and actionable fix."""

    dismissed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("errorBanner")
        self.setStyleSheet(
            "QFrame#errorBanner { background: #361518; border-bottom: 1px solid #7f1d1d; }"
        )
        self.error_code: ErrorCode | None = None
        self.message_text: str = ""

        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 8, 14, 8)
        layout.setSpacing(10)

        self.code_badge = QLabel("ERROR")
        self.code_badge.setStyleSheet(
            "background: #7f1d1d; color: #fecaca; border-radius: 4px; "
            "padding: 2px 7px; font-size: 11px; font-weight: 700;"
        )
        layout.addWidget(self.code_badge)

        self.msg_label = QLabel("")
        self.msg_label.setWordWrap(True)
        self.msg_label.setStyleSheet("color: #fecaca; font-size: 12px;")
        layout.addWidget(self.msg_label, stretch=1)

        self.dismiss_btn = QPushButton("Dismiss")
        self.dismiss_btn.setStyleSheet(
            "QPushButton { background: #4c1d22; color: #fecaca; border: 1px solid #991b1b; "
            "border-radius: 4px; padding: 3px 10px; font-size: 11px; }"
            "QPushButton:hover { background: #632329; }"
        )
        self.dismiss_btn.clicked.connect(self.dismiss)
        layout.addWidget(self.dismiss_btn)

        self.setVisible(False)

    def text(self) -> str:
        return self.message_text

    def show_error(self, message: str, code: ErrorCode | None = None) -> None:
        self.error_code = code
        self.message_text = message
        self.code_badge.setText(code.value if code is not None else "ERROR")
        self.msg_label.setText(message)
        self.setVisible(True)

    def dismiss(self) -> None:
        self.error_code = None
        self.message_text = ""
        self.msg_label.clear()
        self.setVisible(False)
        self.dismissed.emit()


class ToastWidget(QFrame):
    """Non-blocking inline status toast for completed operations."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("toastBanner")
        self.setStyleSheet(
            "QFrame#toastBanner { background: #122b23; border-bottom: 1px solid #065f46; }"
        )
        self.message_text: str = ""

        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 6, 14, 6)
        layout.setSpacing(8)

        self.msg_label = QLabel("")
        self.msg_label.setStyleSheet("color: #a7f3d0; font-size: 12px; font-weight: 500;")
        layout.addWidget(self.msg_label, stretch=1)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide_toast)

        self.setVisible(False)

    def text(self) -> str:
        return self.message_text

    def show_toast(self, message: str, duration_ms: int = 3000) -> None:
        self.message_text = message
        self.msg_label.setText(message)
        self.setVisible(True)
        if duration_ms > 0:
            self._timer.start(duration_ms)

    def hide_toast(self) -> None:
        self._timer.stop()
        self.setVisible(False)


class _PngExportSignals(QObject):
    completed = Signal(str)
    failed = Signal(object)


class _AsyncPngExportTask(QRunnable):
    """Background worker encoding composite RGBA8 PNG off the Qt UI thread."""

    def __init__(
        self,
        *,
        codec: CodecProtocol,
        raster: np.ndarray,
        out_path: Path,
        icc_profile: bytes | None,
    ) -> None:
        super().__init__()
        self.codec = codec
        self.raster = raster
        self.out_path = out_path
        self.icc_profile = icc_profile
        self.signals = _PngExportSignals()

    def run(self) -> None:
        try:
            self.codec.save_png(
                self.raster,
                self.out_path,
                icc_profile=self.icc_profile,
            )
            self.signals.completed.emit(str(self.out_path))
        except Exception as exc:
            self.signals.failed.emit(exc)


class MainWindow(QMainWindow):
    """Comix ImgEdit desktop window supporting Phase 1 & Phase 2 workflows."""

    export_completed = Signal(str)

    def __init__(
        self,
        controller: DocumentController | None = None,
        *,
        engine: EngineProtocol | None = None,
        codec: CodecProtocol | None = None,
        store: ProjectStoreProtocol | None = None,
        output_dir: Path | str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        if controller is not None:
            self.controller = controller
        else:
            self.controller = DocumentController(engine=engine, codec=codec, store=store)

        self._settings = QSettings(_SETTINGS_ORG, _SETTINGS_APP)
        if output_dir is not None:
            self._output_dir = Path(output_dir)
        else:
            saved_out = self._settings.value(_SETTINGS_KEY_OUTPUT_DIR, "")
            self._output_dir = Path(str(saved_out)) if saved_out else DEFAULT_OUTPUT_DIR
        self._open_folder_fn = lambda folder: QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(folder))
        )

        self.setWindowTitle("Comix ImgEdit")
        self.resize(1280, 800)
        self.setAcceptDrops(True)
        self.setStyleSheet(DARK_STYLESHEET)

        self._selected_id: str | None = None
        self._workspace_mode: str = "segments"
        self._last_segment_tool: ViewportTool = ViewportTool.RECT
        self._last_fog_tool: ViewportTool = ViewportTool.FOG_BRUSH
        self._thread_pool = QThreadPool(self)
        self._export_in_flight = False
        self._active_export_tasks: list[_AsyncPngExportTask] = []
        self._piece_watchers: dict[str, PieceFileWatcher] = {}
        self._fog_watcher: PieceFileWatcher | None = None
        self.last_replace_dialog: ReplaceReviewDialog | None = None
        self.last_fog_reimport_dialog: FogReimportDialog | None = None
        self.last_batch_dialog: BatchSummaryDialog | None = None
        self.last_reconstruction_dialog: ReconstructionDialog | None = None

        self._build_ui()
        self._build_shortcuts()
        self._refresh_action_states()

    @property
    def selected_segment_id(self) -> str | None:
        return self._selected_id

    @property
    def workspace_mode(self) -> str:
        return self._workspace_mode

    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("centralRoot")
        root_col = QVBoxLayout(central)
        root_col.setContentsMargins(0, 0, 0, 0)
        root_col.setSpacing(0)

        # 1a. Primary workflow bar
        top_bar = QFrame()
        top_bar.setObjectName("topToolbar")
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(12, 8, 12, 8)
        top_layout.setSpacing(8)

        self.open_btn = QPushButton("Open")
        self.export_piece_btn = QPushButton("Export piece")
        self.krita_btn = QPushButton("Edit in Krita")
        self.replace_btn = QPushButton("Replace…")
        self.export_image_btn = QPushButton("Export image")

        self.open_btn.clicked.connect(self._on_open_clicked)
        self.export_piece_btn.clicked.connect(self._on_export_piece_clicked)
        self.krita_btn.clicked.connect(self._on_edit_in_krita_clicked)
        self.replace_btn.clicked.connect(self._on_replace_clicked)
        self.export_image_btn.clicked.connect(self._on_export_image_clicked)

        for btn in (
            self.open_btn,
            self.export_piece_btn,
            self.krita_btn,
            self.replace_btn,
            self.export_image_btn,
        ):
            top_layout.addWidget(btn)

        mode_sep = QFrame()
        mode_sep.setFrameShape(QFrame.Shape.VLine)
        mode_sep.setStyleSheet("color: #343844;")
        top_layout.addWidget(mode_sep)

        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.mode_segments_btn = QPushButton("Segments")
        self.mode_segments_btn.setObjectName("modeSegmentsBtn")
        self.mode_segments_btn.setIcon(make_tool_icon("mode_segments", size=16))
        self.mode_segments_btn.setIconSize(QSize(16, 16))
        self.mode_segments_btn.setCheckable(True)
        self.mode_segments_btn.setChecked(True)
        self.mode_segments_btn.setToolTip(
            "Piece segmentation, Krita patch round-trip, and partition reconstruction."
        )
        self.mode_fog_btn = QPushButton("Fog Mask")
        self.mode_fog_btn.setObjectName("modeFogBtn")
        self.mode_fog_btn.setIcon(make_tool_icon("fog_cloud", size=16))
        self.mode_fog_btn.setIconSize(QSize(16, 16))
        self.mode_fog_btn.setCheckable(True)
        self.mode_fog_btn.setToolTip(
            "Non-destructive Foreground Protection / Fog Masking for background editing."
        )
        self.mode_resizer_btn = QPushButton("Segment Resizer")
        self.mode_resizer_btn.setObjectName("modeResizerBtn")
        self.mode_resizer_btn.setIcon(make_tool_icon("mode_resizer", size=16))
        self.mode_resizer_btn.setIconSize(QSize(16, 16))
        self.mode_resizer_btn.setCheckable(True)
        self.mode_resizer_btn.setToolTip(
            "Import an external image, resize to manual or selected segment dimensions, "
            "save lossless PNG, or replace the selected segment directly."
        )
        self.mode_obfuscate_btn = QPushButton("Obfuscate / Reverse")
        self.mode_obfuscate_btn.setObjectName("modeObfuscateBtn")
        self.mode_obfuscate_btn.setIcon(make_tool_icon("mode_obfuscate", size=16))
        self.mode_obfuscate_btn.setIconSize(QSize(16, 16))
        self.mode_obfuscate_btn.setCheckable(True)
        self.mode_obfuscate_btn.setToolTip(
            "Lossless reversible vertical/horizontal flip and RGB color-channel switching "
            "for unbiased external sketching and exact restoration."
        )
        self.mode_group.addButton(self.mode_segments_btn)
        self.mode_group.addButton(self.mode_fog_btn)
        self.mode_group.addButton(self.mode_resizer_btn)
        self.mode_group.addButton(self.mode_obfuscate_btn)
        self.mode_segments_btn.clicked.connect(lambda: self.set_workspace_mode("segments"))
        self.mode_fog_btn.clicked.connect(lambda: self.set_workspace_mode("fog"))
        self.mode_resizer_btn.clicked.connect(lambda: self.set_workspace_mode("resizer"))
        self.mode_obfuscate_btn.clicked.connect(lambda: self.set_workspace_mode("obfuscate"))
        top_layout.addWidget(self.mode_segments_btn)
        top_layout.addWidget(self.mode_fog_btn)
        top_layout.addWidget(self.mode_resizer_btn)
        top_layout.addWidget(self.mode_obfuscate_btn)

        top_layout.addStretch(1)

        self.undo_btn = QPushButton("Undo")
        self.redo_btn = QPushButton("Redo")
        self.undo_btn.clicked.connect(self.perform_undo)
        self.redo_btn.clicked.connect(self.perform_redo)
        top_layout.addWidget(self.undo_btn)
        top_layout.addWidget(self.redo_btn)

        root_col.addWidget(top_bar)

        # 1b. Compact secondary project / batch / rebuild bar
        sec_bar = QFrame()
        sec_bar.setObjectName("secondaryToolbar")
        sec_layout = QHBoxLayout(sec_bar)
        sec_layout.setContentsMargins(12, 5, 12, 5)
        sec_layout.setSpacing(6)

        proj_lbl = QLabel("PROJECT & BATCH")
        proj_lbl.setStyleSheet(
            "color: #8b92a0; font-size: 10px; font-weight: 700; letter-spacing: 0.5px; "
            "padding-right: 4px;"
        )
        sec_layout.addWidget(proj_lbl)

        self.save_project_btn = QPushButton("Save .cxproj")
        self.open_project_btn = QPushButton("Open .cxproj")
        self.export_bundle_btn = QPushButton("Export .cxpz")
        self.export_all_btn = QPushButton("Export all pieces…")
        self.export_all_btn.setToolTip(
            "Save/export all created segment pieces at once as lossless PNGs into a folder."
        )
        self.import_folder_btn = QPushButton("Import folder")
        self.generate_btn = QPushButton("Generate…")
        self.rebuild_btn = QPushButton("Rebuild")

        self.save_project_btn.clicked.connect(self._on_save_project_clicked)
        self.open_project_btn.clicked.connect(self._on_open_project_clicked)
        self.export_bundle_btn.clicked.connect(self._on_export_bundle_clicked)
        self.export_all_btn.clicked.connect(self._on_export_all_clicked)
        self.import_folder_btn.clicked.connect(self._on_import_folder_clicked)
        self.generate_btn.clicked.connect(self._on_generate_clicked)
        self.rebuild_btn.clicked.connect(self._on_rebuild_clicked)

        for sbtn in (
            self.save_project_btn,
            self.open_project_btn,
            self.export_bundle_btn,
            self.export_all_btn,
            self.import_folder_btn,
            self.generate_btn,
            self.rebuild_btn,
        ):
            sec_layout.addWidget(sbtn)

        sec_layout.addStretch(1)

        self.output_folder_btn = QPushButton("Output folder")
        self.output_folder_btn.setObjectName("outputFolderBtn")
        self.output_folder_btn.clicked.connect(self._on_open_output_folder_clicked)
        self.change_output_btn = QPushButton("Set output…")
        self.change_output_btn.setObjectName("changeOutputBtn")
        self.change_output_btn.clicked.connect(self._on_change_output_folder_clicked)
        sec_layout.addWidget(self.output_folder_btn)
        sec_layout.addWidget(self.change_output_btn)
        self._refresh_output_folder_tooltips()

        root_col.addWidget(sec_bar)

        # Inline error banner + toast
        self.error_banner = ErrorBannerWidget()
        self.error_banner.dismissed.connect(self.inspector_clear_error_safe)
        root_col.addWidget(self.error_banner)

        self.toast = ToastWidget()
        root_col.addWidget(self.toast)

        # 2. Main workspace stack: Page 0 = canvas (Segments / Fog), Page 1 = Segment Resizer
        self.workspace_stack = QStackedWidget()
        self._canvas_workspace_widget = QWidget()
        body_row = QHBoxLayout(self._canvas_workspace_widget)
        body_row.setContentsMargins(0, 0, 0, 0)
        body_row.setSpacing(0)

        # Left tool rail (stacked: 0 = Segment tools, 1 = Fog Mask tools)
        rail_container = QFrame()
        rail_container.setObjectName("leftToolRail")
        rail_container.setFixedWidth(134)
        rail_outer = QVBoxLayout(rail_container)
        rail_outer.setContentsMargins(0, 0, 0, 0)
        rail_outer.setSpacing(0)

        self.left_rail_stack = QStackedWidget()

        seg_rail = QWidget()
        rail_layout = QVBoxLayout(seg_rail)
        rail_layout.setContentsMargins(8, 12, 8, 12)
        rail_layout.setSpacing(5)

        tools_hdr = QLabel("TOOLS")
        tools_hdr.setStyleSheet(
            "color: #9ca3af; font-size: 10px; font-weight: 700; letter-spacing: 0.6px;"
        )
        rail_layout.addWidget(tools_hdr)

        self.tool_group = QButtonGroup(self)
        self.tool_group.setExclusive(True)

        self.select_tool_btn = QPushButton("Select (V)")
        self.rect_tool_btn = QPushButton("Rect (M)")
        self.pan_tool_btn = QPushButton("Pan")
        self.ellipse_tool_btn = QPushButton("Ellipse (E)")
        self.polygon_tool_btn = QPushButton("Polygon (P)")
        self.bezier_tool_btn = QPushButton("Bézier (B)")
        self.freehand_tool_btn = QPushButton("Freehand (L)")
        self.cut_tool_btn = QPushButton("Cut (C)")

        self._tool_button_map: dict[ViewportTool, QPushButton] = {
            ViewportTool.SELECT: self.select_tool_btn,
            ViewportTool.RECT: self.rect_tool_btn,
            ViewportTool.PAN: self.pan_tool_btn,
            ViewportTool.ELLIPSE: self.ellipse_tool_btn,
            ViewportTool.POLYGON: self.polygon_tool_btn,
            ViewportTool.BEZIER: self.bezier_tool_btn,
            ViewportTool.FREEHAND: self.freehand_tool_btn,
            ViewportTool.CUT: self.cut_tool_btn,
        }

        for tool_enum, t_btn in self._tool_button_map.items():
            t_btn.setCheckable(True)
            t_btn.setIcon(make_tool_icon(tool_enum.value, size=16))
            t_btn.setIconSize(QSize(16, 16))
            self.tool_group.addButton(t_btn)
            t_btn.clicked.connect(lambda _checked=False, te=tool_enum: self.set_active_tool(te))

        self.rect_tool_btn.setChecked(True)

        rail_layout.addWidget(self.select_tool_btn)
        rail_layout.addWidget(self.rect_tool_btn)
        rail_layout.addWidget(self.pan_tool_btn)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("color: #2e323b;")
        rail_layout.addWidget(sep)

        for v_btn in (
            self.ellipse_tool_btn,
            self.polygon_tool_btn,
            self.bezier_tool_btn,
            self.freehand_tool_btn,
            self.cut_tool_btn,
        ):
            rail_layout.addWidget(v_btn)

        # Keep compatibility mapping for any callers referencing phase2_stub_buttons
        self.phase2_stub_buttons: dict[str, QPushButton] = {
            "ellipse": self.ellipse_tool_btn,
            "polygon": self.polygon_tool_btn,
            "bezier": self.bezier_tool_btn,
            "freehand": self.freehand_tool_btn,
            "cut": self.cut_tool_btn,
        }

        rail_layout.addStretch(1)

        # Fog Mask tool rail (page 1)
        fog_rail = QWidget()
        fog_rail_layout = QVBoxLayout(fog_rail)
        fog_rail_layout.setContentsMargins(8, 12, 8, 12)
        fog_rail_layout.setSpacing(5)

        fog_hdr = QLabel("FOG TOOLS")
        fog_hdr.setStyleSheet(
            "color: #93c5fd; font-size: 10px; font-weight: 700; letter-spacing: 0.6px;"
        )
        fog_rail_layout.addWidget(fog_hdr)

        self.fog_tool_group = QButtonGroup(self)
        self.fog_tool_group.setExclusive(True)

        self.fog_brush_btn = QPushButton("Brush (G)")
        self.fog_eraser_btn = QPushButton("Eraser (X)")
        self.fog_circle_btn = QPushButton("Circle")
        self.fog_ellipse_btn = QPushButton("Ellipse (E)")
        self.fog_cloud_btn = QPushButton("Cloud Stamp")
        self.fog_polygon_btn = QPushButton("Polygon (P)")
        self.fog_freehand_btn = QPushButton("Freehand (L)")
        self.fog_rect_btn = QPushButton("Rect (M)")
        self.fog_pan_btn = QPushButton("Pan")

        self._fog_tool_button_map: dict[ViewportTool, QPushButton] = {
            ViewportTool.FOG_BRUSH: self.fog_brush_btn,
            ViewportTool.FOG_ERASER: self.fog_eraser_btn,
            ViewportTool.FOG_CIRCLE: self.fog_circle_btn,
            ViewportTool.ELLIPSE: self.fog_ellipse_btn,
            ViewportTool.FOG_CLOUD: self.fog_cloud_btn,
            ViewportTool.POLYGON: self.fog_polygon_btn,
            ViewportTool.FREEHAND: self.fog_freehand_btn,
            ViewportTool.RECT: self.fog_rect_btn,
            ViewportTool.PAN: self.fog_pan_btn,
        }

        for tool_enum, f_btn in self._fog_tool_button_map.items():
            f_btn.setCheckable(True)
            accent = "#f87171" if tool_enum == ViewportTool.FOG_ERASER else "#38bdf8"
            f_btn.setIcon(make_tool_icon(tool_enum.value, size=16, accent_hex=accent))
            f_btn.setIconSize(QSize(16, 16))
            self.fog_tool_group.addButton(f_btn)
            f_btn.clicked.connect(lambda _checked=False, te=tool_enum: self.set_active_tool(te))
            fog_rail_layout.addWidget(f_btn)
        self.fog_brush_btn.setChecked(True)
        fog_rail_layout.addStretch(1)

        self.left_rail_stack.addWidget(seg_rail)
        self.left_rail_stack.addWidget(fog_rail)
        self.left_rail_stack.setCurrentIndex(0)
        rail_outer.addWidget(self.left_rail_stack)
        body_row.addWidget(rail_container)

        # Center stack: Empty state (0) or ViewportWidget (1)
        self.center_stack = QStackedWidget()

        self.empty_state_widget = QWidget()
        empty_outer = QVBoxLayout(self.empty_state_widget)
        empty_outer.setContentsMargins(40, 40, 40, 40)
        empty_outer.setAlignment(Qt.AlignmentFlag.AlignCenter)

        drop_card = QFrame()
        drop_card.setObjectName("emptyDropCard")
        drop_card.setFixedSize(460, 260)
        drop_card.setStyleSheet(
            "QFrame#emptyDropCard { background: #1e2026; border: 2px dashed #383d48; "
            "border-radius: 10px; }"
        )
        card_col = QVBoxLayout(drop_card)
        card_col.setAlignment(Qt.AlignmentFlag.AlignCenter)
        card_col.setSpacing(12)

        title_lbl = QLabel("Comix ImgEdit")
        title_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title_lbl.setStyleSheet("color: #f3f4f6; font-size: 22px; font-weight: 700;")

        sub_lbl = QLabel("Drop a PNG or JPEG image here, or open an image / .cxproj to begin.")
        sub_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub_lbl.setStyleSheet("color: #9ca3af; font-size: 13px;")

        self.empty_open_btn = QPushButton("Open image")
        self.empty_open_btn.setObjectName("primaryOpenBtn")
        self.empty_open_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.empty_open_btn.clicked.connect(self._on_open_clicked)

        card_col.addWidget(title_lbl)
        card_col.addWidget(sub_lbl)
        card_col.addWidget(self.empty_open_btn, alignment=Qt.AlignmentFlag.AlignCenter)
        empty_outer.addWidget(drop_card)

        self.viewport = ViewportWidget()
        self.viewport.cursor_info.connect(self._on_viewport_cursor_info)
        self.viewport.zoom_changed.connect(self._on_viewport_zoom_changed)
        self.viewport.rect_drawn.connect(self._on_viewport_rect_drawn)
        self.viewport.rect_modified.connect(self._on_viewport_rect_modified)
        self.viewport.shape_drawn.connect(self._on_viewport_shape_drawn)
        self.viewport.cut_drawn.connect(self._on_viewport_cut_drawn)
        self.viewport.fog_brush_stroke.connect(self._on_viewport_fog_brush_stroke)
        self.viewport.fog_live_stroke_finished.connect(self._on_viewport_fog_live_stroke_finished)
        self.viewport.fog_cloud_stamped.connect(self._on_viewport_fog_cloud_stamped)
        self.viewport.fog_circle_drawn.connect(self._on_viewport_fog_circle_drawn)
        self.viewport.fog_brush_radius_step.connect(self._on_fog_brush_radius_step)
        self.viewport.segment_selected.connect(self._on_segment_selected)
        self.viewport.segment_delete_requested.connect(self._on_canvas_segment_delete)
        self.viewport.file_dropped.connect(self.handle_dropped_file)
        self.viewport.file_dropped_on_segment.connect(self._on_file_dropped_on_segment)
        self.viewport.tool_changed.connect(self._sync_tool_buttons)

        self.center_stack.addWidget(self.empty_state_widget)
        self.center_stack.addWidget(self.viewport)
        self.center_stack.setCurrentIndex(0)
        body_row.addWidget(self.center_stack, stretch=1)

        # Right pane (stacked: 0 = Segment Inspector, 1 = Fog Mask Panel)
        inspector_frame = QFrame()
        inspector_frame.setObjectName("rightInspectorPane")
        insp_layout = QVBoxLayout(inspector_frame)
        insp_layout.setContentsMargins(0, 0, 0, 0)
        self.right_pane_stack = QStackedWidget()

        self.inspector = InspectorWidget()
        self.inspector.rect_committed.connect(self._on_inspector_rect_committed)
        self.inspector.duplicate_requested.connect(self._on_inspector_duplicate_requested)
        self.inspector.segment_selected.connect(self._on_segment_selected)
        self.inspector.delete_requested.connect(self._on_inspector_delete_requested)
        self.inspector.delete_all_requested.connect(self._on_inspector_delete_all_requested)
        self.inspector.export_all_requested.connect(self._on_export_all_clicked)
        self.inspector.z_order_changed.connect(self._on_inspector_z_order_changed)
        self.inspector.feather_changed.connect(self._on_inspector_feather_changed)
        self.inspector.context_margin_changed.connect(self._on_inspector_margin_changed)
        self.inspector.constraints_changed.connect(self._on_inspector_constraints_changed)
        self.inspector.roi_toggle_requested.connect(self._on_roi_toggle_requested)
        self.inspector.roi_clear_requested.connect(self._on_roi_clear_requested)

        self.fog_panel = FogPanelWidget()
        self.fog_panel.brush_size_changed.connect(self._on_fog_brush_size_changed)
        self.fog_panel.morph_requested.connect(self._on_fog_morph_requested)
        self.fog_panel.auto_mask_requested.connect(self._on_fog_auto_mask_requested)
        self.fog_panel.clear_mask_requested.connect(self._on_fog_clear_mask_requested)
        self.fog_panel.fog_visibility_changed.connect(self._on_fog_visibility_changed)
        self.fog_panel.view_mode_changed.connect(self._on_fog_view_mode_changed)
        self.fog_panel.boundary_mode_changed.connect(self._on_fog_boundary_mode_changed)
        self.fog_panel.export_masked_requested.connect(self._on_fog_export_masked_clicked)
        self.fog_panel.edit_masked_krita_requested.connect(self._on_fog_edit_krita_clicked)
        self.fog_panel.reimport_bg_requested.connect(self._on_fog_reimport_bg_clicked)
        self.fog_panel.resize_reimport_bg_requested.connect(self._on_fog_resize_reimport_clicked)
        self.fog_panel.export_final_requested.connect(self._on_fog_export_final_clicked)
        self.fog_panel.add_mask_requested.connect(self._on_fog_add_mask_clicked)
        self.fog_panel.mask_selected.connect(self._on_fog_mask_selected)
        self.fog_panel.mask_active_toggled.connect(self._on_fog_mask_active_toggled)
        self.fog_panel.rename_mask_requested.connect(self._on_fog_mask_renamed)
        self.fog_panel.delete_mask_requested.connect(self._on_fog_mask_deleted)

        self.right_pane_stack.addWidget(self.inspector)
        self.right_pane_stack.addWidget(self.fog_panel)
        self.right_pane_stack.setCurrentIndex(0)
        insp_layout.addWidget(self.right_pane_stack)
        body_row.addWidget(inspector_frame)

        self.segment_resizer = SegmentResizerWidget()
        self.segment_resizer.import_image_requested.connect(self._on_resizer_import_clicked)
        self.segment_resizer.import_folder_requested.connect(
            self._on_resizer_choose_folder_clicked
        )
        self.segment_resizer.file_dropped.connect(self.import_resizer_image)
        self.segment_resizer.folder_dropped.connect(self.import_resizer_folder)
        self.segment_resizer.folder_image_selected.connect(self._on_resizer_folder_image_selected)
        self.segment_resizer.batch_replace_requested.connect(self.apply_resizer_batch_replace)
        self.segment_resizer.save_resized_requested.connect(self._on_resizer_save_clicked)
        self.segment_resizer.replace_segment_requested.connect(self.apply_resizer_to_segment)
        self.segment_resizer.apply_fog_bg_requested.connect(self.apply_resizer_as_fog_background)
        self.segment_resizer.segment_choice_changed.connect(self._on_resizer_segment_chosen)
        self.segment_resizer.resize_error.connect(self.show_comix_error)

        self.obfuscate_tab = ObfuscateTabWidget()
        self.obfuscate_tab.load_external_requested.connect(self._on_obfuscate_load_external_clicked)
        self.obfuscate_tab.file_dropped.connect(self.load_obfuscate_external_image)
        self.obfuscate_tab.export_png_requested.connect(self._on_obfuscate_export_clicked)
        self.obfuscate_tab.apply_canvas_requested.connect(self.apply_obfuscate_to_main_canvas)
        self.obfuscate_tab.save_preset_requested.connect(self._on_obfuscate_save_preset_clicked)
        self.obfuscate_tab.load_preset_requested.connect(self._on_obfuscate_load_preset_clicked)
        self.obfuscate_tab.config_changed.connect(self._on_obfuscate_config_changed)
        self.obfuscate_tab.recipe_error.connect(self.show_comix_error)
        self.obfuscate_tab.info_toast.connect(self.toast.show_toast)
        saved_recipe = str(self._settings.value(_SETTINGS_KEY_OBFUSCATE_RECIPE, "") or "")
        if saved_recipe:
            try:
                from comix_imgedit.core.obfuscate import ObfuscateConfig

                self.obfuscate_tab.apply_config(
                    ObfuscateConfig.from_recipe_code(saved_recipe), emit_signal=False
                )
            except ComixError:
                pass

        self.workspace_stack.addWidget(self._canvas_workspace_widget)
        self.workspace_stack.addWidget(self.segment_resizer)
        self.workspace_stack.addWidget(self.obfuscate_tab)
        self.workspace_stack.setCurrentWidget(self._canvas_workspace_widget)

        root_col.addWidget(self.workspace_stack, stretch=1)
        self.setCentralWidget(central)

        # 3. Status bar (#b8bcc6 on #1d1f24)
        status = QStatusBar(self)
        status.setSizeGripEnabled(False)
        self.cursor_label = QLabel("Cursor: (—, —)")
        self.rgba_label = QLabel("RGBA: (—, —, —, —)")
        self.zoom_label = QLabel("Zoom: 100%")
        self.canvas_size_label = QLabel("Canvas: —")
        self.format_label = QLabel("RGBA8 / sRGB")
        self.progress_label = QLabel("")
        self.progress_label.setStyleSheet("color: #60a5fa; font-weight: 600;")

        for lbl in (
            self.cursor_label,
            self.rgba_label,
            self.zoom_label,
            self.canvas_size_label,
            self.format_label,
        ):
            lbl.setStyleSheet("color: #b8bcc6; padding: 0 8px;")
            status.addWidget(lbl)
        status.addPermanentWidget(self.progress_label)
        self.setStatusBar(status)

    def _build_shortcuts(self) -> None:
        QShortcut(QKeySequence.StandardKey.Undo, self, activated=self.perform_undo)
        QShortcut(QKeySequence.StandardKey.Redo, self, activated=self.perform_redo)
        QShortcut(QKeySequence("Ctrl+Y"), self, activated=self.perform_redo)

        shortcut_map = {
            "V": ViewportTool.SELECT,
            "M": ViewportTool.RECT,
            "E": ViewportTool.ELLIPSE,
            "P": ViewportTool.POLYGON,
            "B": ViewportTool.BEZIER,
            "L": ViewportTool.FREEHAND,
            "C": ViewportTool.CUT,
            "G": ViewportTool.FOG_BRUSH,
            "X": ViewportTool.FOG_ERASER,
        }
        self._tool_shortcuts: dict[str, QShortcut] = {}
        for key_str, tool_enum in shortcut_map.items():
            sc = QShortcut(
                QKeySequence(key_str),
                self,
                activated=lambda te=tool_enum: self._on_tool_shortcut(te),
            )
            self._tool_shortcuts[key_str] = sc

    def _on_tool_shortcut(self, tool: ViewportTool) -> None:
        if self._workspace_mode in ("resizer", "obfuscate"):
            return
        if self._workspace_mode == "fog":
            if tool in self._fog_tool_button_map:
                self.set_active_tool(tool)
        else:
            if tool in self._tool_button_map:
                self.set_active_tool(tool)

    def set_workspace_mode(self, mode: str) -> None:
        """Switch between 'segments', 'fog', 'resizer', and 'obfuscate'."""
        if mode not in ("segments", "fog", "resizer", "obfuscate"):
            return
        if mode == self._workspace_mode:
            return
        if self._workspace_mode == "segments":
            self._last_segment_tool = self.viewport.tool
        elif self._workspace_mode == "fog":
            self._last_fog_tool = self.viewport.tool

        self._workspace_mode = mode
        is_fog = mode == "fog"
        is_resizer = mode == "resizer"
        is_obfuscate = mode == "obfuscate"
        self.mode_segments_btn.setChecked(mode == "segments")
        self.mode_fog_btn.setChecked(is_fog)
        self.mode_resizer_btn.setChecked(is_resizer)
        self.mode_obfuscate_btn.setChecked(is_obfuscate)

        if is_resizer:
            self.workspace_stack.setCurrentWidget(self.segment_resizer)
            self._sync_resizer_segments()
            self._refresh_action_states()
            return

        if is_obfuscate:
            self.workspace_stack.setCurrentWidget(self.obfuscate_tab)
            self._sync_obfuscate_canvas()
            self._refresh_action_states()
            return

        self.workspace_stack.setCurrentWidget(self._canvas_workspace_widget)
        self.left_rail_stack.setCurrentIndex(1 if is_fog else 0)
        self.right_pane_stack.setCurrentIndex(1 if is_fog else 0)
        self.viewport.set_fog_mode(is_fog)
        self.viewport.set_fog_brush_radius(float(self.fog_panel.brush_size_spin.value()))

        next_tool = self._last_fog_tool if is_fog else self._last_segment_tool
        self.set_active_tool(next_tool)

        if self.controller.is_open:
            if is_fog:
                if self.controller.base_raster is None:
                    self.show_error(
                        "Fog Mask mode requires the original base image (unavailable in "
                        "base-free reconstruction mode).",
                        ErrorCode.E_CORRUPT_FILE,
                    )
                else:
                    self.controller.ensure_fog_mask()
                    self._refresh_fog_display(fit=False, underlay_changed=True)
            elif self.controller.composite_raster is not None:
                self.viewport.set_raster(self.controller.composite_raster, fit=False)
        self._sync_fog_panel_ui()
        self._refresh_action_states()

    def inspector_clear_error_safe(self) -> None:
        if hasattr(self, "inspector"):
            self.inspector.clear_inline_error()

    def set_active_tool(self, tool: ViewportTool | str) -> None:
        t = ViewportTool(tool)
        self.viewport.set_tool(t)
        self._sync_tool_buttons(t)

    def _sync_tool_buttons(self, tool: ViewportTool | str) -> None:
        t = ViewportTool(tool)
        for te, btn in self._tool_button_map.items():
            btn.setChecked(te == t)
        for te, btn in self._fog_tool_button_map.items():
            btn.setChecked(te == t)

    def show_error(self, message: str, code: ErrorCode | None = None) -> None:
        full_msg = message
        if code is not None and code in ERROR_ACTION_HINTS:
            hint = ERROR_ACTION_HINTS[code]
            if "Nothing was applied" not in full_msg and hint not in full_msg:
                full_msg = f"{full_msg} {hint}"
        self.error_banner.show_error(full_msg, code=code)

    def show_comix_error(self, err: ComixError, *, also_inspector: bool = False) -> None:
        self.show_error(err.message, code=err.code)
        if also_inspector:
            self.inspector.show_inline_error(err.message)

    def dismiss_error(self) -> None:
        self.error_banner.dismiss()
        self.inspector.clear_inline_error()

    # --- Testable & programmatic workflow helpers ---

    def open_image_path(
        self,
        path: Path | str,
        *,
        project_dir: Path | None = None,
        confirm_16bit_downconvert: bool = False,
    ) -> bool:
        self.dismiss_error()
        self._clear_piece_watchers()
        src = Path(path)
        try:
            manifest = self.controller.open_image(
                src,
                project_dir=project_dir,
                confirm_16bit_downconvert=confirm_16bit_downconvert,
            )
        except ComixError as err:
            self.show_comix_error(err)
            return False

        assert self.controller.composite_raster is not None
        assert self.controller.base_raster is not None

        self._selected_id = None
        self.center_stack.setCurrentWidget(self.viewport)
        self.inspector.set_document_open(True)
        self.fog_panel.set_document_open(True)
        if self._workspace_mode == "fog":
            self.controller.ensure_fog_mask()
            self._refresh_fog_display(fit=True, underlay_changed=True)
        else:
            self.viewport.set_raster(self.controller.composite_raster, fit=True)
        self._sync_segments_ui()
        self._sync_fog_panel_ui()

        cw, ch = manifest.canvas.width, manifest.canvas.height
        self.canvas_size_label.setText(f"Canvas: {cw}×{ch}")
        has_icc = self.controller.base_raster.icc_profile is not None
        self.format_label.setText(
            "RGBA8 / sRGB · ICC embedded" if has_icc else "RGBA8 / sRGB"
        )
        self.setWindowTitle(f"Comix ImgEdit — {src.name}")

        notices = self.controller.base_raster.notices
        if notices:
            self.toast.show_toast(f"Opened {src.name} ({notices[0]})")
        else:
            self.toast.show_toast(f"Opened {src.name} ({cw}×{ch} px)")
        self._refresh_action_states()
        return True

    def open_project_path(self, project_dir: Path | str) -> bool:
        """Open a .cxproj folder (or .cxpz archive) and switch to viewport."""
        self.dismiss_error()
        self._clear_piece_watchers()
        proj = Path(project_dir)
        try:
            manifest = self.controller.open_project(proj)
        except ComixError as err:
            self.show_comix_error(err)
            return False

        assert self.controller.composite_raster is not None
        self._selected_id = manifest.segments[-1].id if manifest.segments else None
        self.center_stack.setCurrentWidget(self.viewport)
        self.inspector.set_document_open(True)
        self.fog_panel.set_document_open(self.controller.base_raster is not None)
        if self._workspace_mode == "fog" and self.controller.base_raster is not None:
            self.controller.ensure_fog_mask()
            self._refresh_fog_display(fit=True, underlay_changed=True)
        else:
            self.viewport.set_raster(self.controller.composite_raster, fit=True)
        self._sync_segments_ui()
        self._sync_fog_panel_ui()

        cw, ch = manifest.canvas.width, manifest.canvas.height
        self.canvas_size_label.setText(f"Canvas: {cw}×{ch}")
        if self.controller.reconstruction_mode:
            self.format_label.setText("RGBA8 / Reconstruction mode")
            rep = self.controller.last_coverage_report
            if rep is not None and not rep.is_complete:
                self.show_error(
                    f"Opened project without base.png ({rep.missing_pixels:,} missing px).",
                    ErrorCode.E_INCOMPLETE_COVERAGE,
                )
            else:
                self.toast.show_toast(f"Opened {proj.name} in reconstruction mode")
        else:
            has_icc = (
                self.controller.base_raster is not None
                and self.controller.base_raster.icc_profile is not None
            )
            self.format_label.setText(
                "RGBA8 / sRGB · ICC embedded" if has_icc else "RGBA8 / sRGB"
            )
            self.toast.show_toast(f"Opened project {proj.name}")

        self.setWindowTitle(f"Comix ImgEdit — {proj.name}")
        self._refresh_action_states()
        return True

    def save_project_to(self, project_dir: Path | str | None = None) -> Path | None:
        self.dismiss_error()
        try:
            saved_dir = self.controller.save_project(project_dir)
        except ComixError as err:
            self.show_comix_error(err)
            return None
        self.toast.show_toast(f"Saved project to {saved_dir.name}")
        self._refresh_action_states()
        return saved_dir

    def export_bundle_to(self, bundle_path: Path | str) -> Path | None:
        self.dismiss_error()
        try:
            out = self.controller.export_bundle(bundle_path)
        except ComixError as err:
            self.show_comix_error(err)
            return None
        self.toast.show_toast(f"Exported bundle {out.name}")
        return out

    def export_all_to(self, out_dir: Path | str | None = None) -> list[Path] | None:
        self.dismiss_error()
        try:
            paths = self.controller.export_all(out_dir=out_dir)
        except ComixError as err:
            self.show_comix_error(err)
            return None
        self._sync_segments_ui()
        self._refresh_action_states()
        seg_count = (
            len(self.controller.manifest.segments)
            if self.controller.manifest is not None
            else len(paths)
        )
        dest_name = Path(out_dir).name if out_dir is not None else "pieces"
        if len(paths) == seg_count:
            self.toast.show_toast(f"Exported {seg_count} piece(s) to {dest_name}")
        else:
            self.toast.show_toast(
                f"Exported {seg_count} piece(s) ({len(paths)} file(s)) to {dest_name}"
            )
        return paths

    def import_batch_folder(
        self,
        folder_path: Path | str,
        *,
        modal: bool = True,
    ) -> BatchSummaryDialog | BatchImportReport | None:
        self.dismiss_error()
        try:
            report = self.controller.import_folder(folder_path)
        except ComixError as err:
            self.show_comix_error(err)
            return None

        if self.controller.composite_raster is not None:
            self.viewport.set_raster(self.controller.composite_raster, fit=False)
        self._sync_segments_ui()
        self._refresh_action_states()

        dlg = BatchSummaryDialog(report, parent=self)
        self.last_batch_dialog = dlg
        if modal:
            dlg.exec()
            return report
        dlg.show()
        return dlg

    def build_reconstruction_dialog(
        self,
        report: CoverageReport | None = None,
        *,
        default_out_path: Path | None = None,
    ) -> ReconstructionDialog | None:
        """Build a connected ReconstructionDialog (handling E_INCOMPLETE_COVERAGE via banner)."""
        resolved_report = report
        if resolved_report is None:
            try:
                _canvas, resolved_report = self.controller.rebuild_from_pieces(
                    allow_incomplete=False
                )
                self.dismiss_error()
            except ComixError as err:
                if err.code == ErrorCode.E_INCOMPLETE_COVERAGE:
                    self.show_comix_error(err)
                    _canvas, resolved_report = self.controller.rebuild_from_pieces(
                        allow_incomplete=True
                    )
                else:
                    self.show_comix_error(err)
                    return None

        def _do_export(allow_inc: bool) -> Path | bool | None:
            out_path = default_out_path
            if out_path is None:
                chosen, _ = QFileDialog.getSaveFileName(
                    self,
                    "Export Rebuilt Canvas PNG",
                    "rebuilt.png",
                    "PNG Image (*.png)",
                )
                if not chosen:
                    return False
                out_path = Path(chosen)
            try:
                rebuilt_arr, _rep = self.controller.rebuild_from_pieces(
                    allow_incomplete=allow_inc
                )
                self.controller.codec.save_png(
                    rebuilt_arr,
                    out_path,
                    icc_profile=self.controller._current_icc_profile(),
                )
            except ComixError as exc:
                self.show_comix_error(exc)
                return False
            self.toast.show_toast(f"Exported rebuilt PNG to {out_path.name}")
            return out_path

        dlg = ReconstructionDialog(
            resolved_report,
            export_callback=_do_export,
            parent=self,
        )
        self.last_reconstruction_dialog = dlg
        return dlg

    def trigger_rebuild(
        self,
        *,
        modal: bool = True,
        default_out_path: Path | None = None,
    ) -> ReconstructionDialog | bool | None:
        dlg = self.build_reconstruction_dialog(default_out_path=default_out_path)
        if dlg is None:
            return False if modal else None
        if modal:
            code = dlg.exec()
            return code == int(QDialog.DialogCode.Accepted)
        dlg.show()
        return dlg

    def add_rect_segment(self, rect: RectI, name: str | None = None) -> SegmentRecord | None:
        self.dismiss_error()
        try:
            seg = self.controller.add_rect_segment(rect, name=name)
        except ComixError as err:
            self.show_comix_error(err, also_inspector=True)
            return None
        self._selected_id = seg.id
        self._sync_segments_ui()
        self._refresh_action_states()
        return seg

    def add_vector_segment(
        self,
        kind: SegmentKind | str,
        geometry: dict[str, Any] | None,
        mask_full: np.ndarray | None = None,
        name: str | None = None,
    ) -> SegmentRecord | None:
        self.dismiss_error()
        try:
            seg = self.controller.add_vector_segment(
                kind, geometry, mask_full=mask_full, name=name
            )
        except ComixError as err:
            self.show_comix_error(err, also_inspector=True)
            return None
        self._selected_id = seg.id
        self._sync_segments_ui()
        self._refresh_action_states()
        return seg

    def cut_segment(
        self,
        seg_id: str,
        polyline: list[tuple[float, float]] | list[list[float]],
    ) -> tuple[SegmentRecord, SegmentRecord] | None:
        self.dismiss_error()
        try:
            seg_a, seg_b = self.controller.cut_segment(seg_id, polyline)
        except ComixError as err:
            self.show_comix_error(err, also_inspector=True)
            return None
        self._selected_id = seg_b.id
        self._sync_segments_ui()
        self._refresh_action_states()
        self.toast.show_toast(f"Split {seg_id} into {seg_a.id} and {seg_b.id}")
        return seg_a, seg_b

    def move_segment_z(self, seg_id: str, delta: int) -> SegmentRecord | None:
        self.dismiss_error()
        try:
            seg = self.controller.move_segment_z(seg_id, delta)
        except ComixError as err:
            self.show_comix_error(err, also_inspector=True)
            return None
        if self.controller.composite_raster is not None:
            self.viewport.update_region(seg.export_rect, self.controller.composite_raster)
        self._selected_id = seg.id
        self._sync_segments_ui()
        self._refresh_action_states()
        return seg

    def select_segment(self, seg_id: str | None) -> None:
        if not seg_id:
            self._selected_id = None
        elif self.controller.is_open and self.controller.manifest is not None:
            found = self.controller.manifest.get_segment(seg_id)
            self._selected_id = found.id if found is not None else None
        else:
            self._selected_id = None
        self._sync_segments_ui()
        self._refresh_action_states()

    def export_piece_to(
        self,
        out_path: Path | str | None = None,
        seg_id: str | None = None,
    ) -> Path | None:
        target_id = seg_id or self._selected_id
        if not target_id:
            self.show_error("Select a segment before exporting a piece.", ErrorCode.E_UNKNOWN_ID)
            return None
        self.dismiss_error()
        try:
            saved_path = self.controller.export_segment(target_id, out_path=out_path)
        except ComixError as err:
            self.show_comix_error(err)
            return None

        self._sync_segments_ui()
        self._refresh_action_states()
        self.toast.show_toast(f"Exported {target_id} to {saved_path.name}")
        return saved_path

    def prepare_replace_dialog(
        self,
        png_path: Path | str,
        seg_id: str | None = None,
    ) -> tuple[ReplaceReviewDialog, CanonicalRaster] | None:
        """Validate replacement PNG and construct a connected ReplaceReviewDialog."""
        target_id = seg_id or self._selected_id
        if not target_id:
            self.show_error("Select a segment to replace.", ErrorCode.E_UNKNOWN_ID)
            return None

        self.dismiss_error()
        src = Path(png_path)
        try:
            candidate, stats = self.controller.prepare_replace(target_id, src)
            seg = self.controller.get_segment(target_id)
            before_reg, after_reg = self.controller.compute_preview_region_in_context(
                seg.id, candidate.data
            )
        except ComixError as err:
            self.show_comix_error(err)
            return None

        assert self.controller.composite_raster is not None
        dlg = ReplaceReviewDialog(
            segment=seg,
            canvas_raster=self.controller.composite_raster,
            before_region=before_reg,
            after_region=after_reg,
            stats=stats,
            source_name=src.name,
            parent=self,
        )

        def _apply_accepted() -> None:
            self._apply_verified_replacement(seg.id, candidate, src.name)

        dlg.accepted.connect(_apply_accepted)
        self.last_replace_dialog = dlg
        return dlg, candidate

    def refresh(self) -> None:
        """Synchronize viewport overlays, inspector state, and toolbar actions."""
        if self.controller.is_open and self.controller.composite_raster is not None:
            if not self.viewport.has_raster or self.viewport.canvas_size != (
                self.controller.composite_raster.shape[1],
                self.controller.composite_raster.shape[0],
            ):
                self.center_stack.setCurrentWidget(self.viewport)
                self.viewport.set_raster(self.controller.composite_raster, fit=True)
            self.inspector.set_document_open(True)
        self._sync_segments_ui()
        self._refresh_action_states()

    def build_replace_dialog(
        self,
        png_path: Path | str,
        seg_id: str | None = None,
    ) -> ReplaceReviewDialog | None:
        """Construct and return a ReplaceReviewDialog without showing or blocking."""
        prepared = self.prepare_replace_dialog(png_path, seg_id=seg_id)
        return prepared[0] if prepared is not None else None

    def trigger_replace_dialog(
        self,
        png_path: Path | str,
        seg_id: str | None = None,
        *,
        modal: bool = True,
    ) -> ReplaceReviewDialog | bool | None:
        """Open Replace Review dialog; when modal=False, shows & returns the dialog directly."""
        prepared = self.prepare_replace_dialog(png_path, seg_id=seg_id)
        if prepared is None:
            return False if modal else None
        dlg, _candidate = prepared
        if modal:
            code = dlg.exec()
            return code == int(QDialog.DialogCode.Accepted)
        dlg.show()
        return dlg

    def export_image_async(self, out_path: Path | str) -> None:
        """Encode composite PNG on QThreadPool without blocking the Qt UI thread."""
        if not self.controller.is_open or self.controller.composite_raster is None:
            return
        self.dismiss_error()
        target = Path(out_path)
        snapshot = self.controller.composite_raster.copy()
        icc = self.controller._current_icc_profile()

        task = _AsyncPngExportTask(
            codec=self.controller.codec,
            raster=snapshot,
            out_path=target,
            icc_profile=icc,
        )
        self._active_export_tasks.append(task)
        self._export_in_flight = True
        self.progress_label.setText("Exporting PNG…")
        self._refresh_action_states()

        def _done(saved_str: str) -> None:
            if task in self._active_export_tasks:
                self._active_export_tasks.remove(task)
            self._export_in_flight = bool(self._active_export_tasks)
            self.progress_label.setText("Exporting PNG…" if self._export_in_flight else "")
            self._refresh_action_states()
            self.toast.show_toast(f"Exported image to {Path(saved_str).name}")
            self.export_completed.emit(saved_str)

        def _failed(exc: object) -> None:
            if task in self._active_export_tasks:
                self._active_export_tasks.remove(task)
            self._export_in_flight = bool(self._active_export_tasks)
            self.progress_label.setText("Exporting PNG…" if self._export_in_flight else "")
            self._refresh_action_states()
            if isinstance(exc, ComixError):
                self.show_comix_error(exc)
            else:
                self.show_error(f"Failed to export PNG: {exc}")

        task.signals.completed.connect(_done)
        task.signals.failed.connect(_failed)
        self._thread_pool.start(task)

    def wait_for_exports(self, timeout_ms: int = 5000) -> bool:
        return self._thread_pool.waitForDone(timeout_ms)

    def perform_undo(self) -> bool:
        if not self.controller.is_open or not self.controller.undo_stack.can_undo:
            return False
        self.dismiss_error()
        dirty = self.controller.undo()
        if self._workspace_mode == "fog" and self.controller.base_raster is not None:
            self._refresh_fog_display(
                fit=False,
                underlay_changed=True,
                dirty_rect=dirty,
            )
        elif dirty is not None and self.controller.composite_raster is not None:
            self.viewport.update_region(dirty, self.controller.composite_raster)
        self._sync_segments_ui()
        self._sync_fog_panel_ui()
        self._refresh_action_states()
        self.toast.show_toast("Undid last action")
        return dirty is not None

    def perform_redo(self) -> bool:
        if not self.controller.is_open or not self.controller.undo_stack.can_redo:
            return False
        self.dismiss_error()
        dirty = self.controller.redo()
        if self._workspace_mode == "fog" and self.controller.base_raster is not None:
            self._refresh_fog_display(
                fit=False,
                underlay_changed=True,
                dirty_rect=dirty,
            )
        elif dirty is not None and self.controller.composite_raster is not None:
            self.viewport.update_region(dirty, self.controller.composite_raster)
        self._sync_segments_ui()
        self._sync_fog_panel_ui()
        self._refresh_action_states()
        self.toast.show_toast("Redid action")
        return dirty is not None

    def handle_dropped_file(self, local_path: str) -> None:
        path = Path(local_path)
        if self._workspace_mode == "resizer":
            if path.is_dir():
                self.import_resizer_folder(path)
            else:
                self.import_resizer_image(path)
            return
        if self._workspace_mode == "obfuscate":
            self.load_obfuscate_external_image(path)
            return
        if (
            self._workspace_mode == "segments"
            and self.controller.is_open
            and self._selected_id is not None
            and path.suffix.lower() == ".png"
        ):
            self.trigger_replace_dialog(path, seg_id=self._selected_id, modal=True)
        else:
            self.open_image_path(path)

    def _on_file_dropped_on_segment(self, seg_id: str, local_path: str) -> None:
        self._selected_id = seg_id
        self._sync_segments_ui()
        self._refresh_action_states()
        self.trigger_replace_dialog(Path(local_path), seg_id=seg_id, modal=True)

    # --- Internal UI callbacks ---

    def _apply_verified_replacement(
        self,
        seg_id: str,
        candidate: CanonicalRaster,
        source_name: str,
    ) -> None:
        try:
            seg = self.controller.apply_replace(seg_id, candidate, source_name=source_name)
        except ComixError as err:
            self.show_comix_error(err)
            return
        if self.controller.composite_raster is not None:
            self.viewport.update_region(seg.export_rect, self.controller.composite_raster)
        self._selected_id = seg.id
        self._sync_segments_ui()
        self._refresh_action_states()
        self.toast.show_toast(f"Applied replacement to {seg.id}")

    def _on_open_clicked(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Image",
            "",
            "Images (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff)",
        )
        if not file_path:
            return
        try:
            self.controller.codec.decode_image(Path(file_path))
        except ComixError as err:
            if err.code == ErrorCode.E_BIT_DEPTH:
                ans = QMessageBox.question(
                    self,
                    "16-bit PNG Downconversion",
                    f"{err.message}\n\nConvert 16-bit channels to 8-bit RGBA8 via rounding?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                )
                if ans == QMessageBox.StandardButton.Yes:
                    self.open_image_path(file_path, confirm_16bit_downconvert=True)
                return
        self.open_image_path(file_path)

    @property
    def output_dir(self) -> Path:
        return self._output_dir

    def set_output_dir(self, folder: Path | str, *, persist: bool = True) -> Path:
        target = Path(folder)
        self._output_dir = target
        if persist:
            self._settings.setValue(_SETTINGS_KEY_OUTPUT_DIR, str(target))
        self._refresh_output_folder_tooltips()
        return target

    def ensure_output_dir(self) -> Path:
        try:
            self._output_dir.mkdir(parents=True, exist_ok=True)
            return self._output_dir
        except OSError:
            fallback = Path.home() / "Pictures" / "comix-edit"
            fallback.mkdir(parents=True, exist_ok=True)
            return fallback

    def open_output_folder(self) -> Path:
        folder = self.ensure_output_dir()
        self._open_folder_fn(folder)
        self.toast.show_toast(f"Opened output folder: {folder}")
        return folder

    def _refresh_output_folder_tooltips(self) -> None:
        self.output_folder_btn.setToolTip(f"Open output folder in Explorer:\n{self._output_dir}")
        self.change_output_btn.setToolTip(
            f"Change default output folder (current: {self._output_dir})"
        )

    def _on_open_output_folder_clicked(self) -> None:
        self.open_output_folder()

    def _on_change_output_folder_clicked(self) -> None:
        start_dir = (
            str(self._output_dir)
            if self._output_dir.exists()
            else str(self._output_dir.parent)
        )
        chosen = QFileDialog.getExistingDirectory(self, "Choose Output Folder", start_dir)
        if chosen:
            new_dir = self.set_output_dir(chosen, persist=True)
            self.toast.show_toast(f"Output folder set to {new_dir}")

    def _on_save_project_clicked(self) -> None:
        if not self.controller.is_open:
            return
        chosen = QFileDialog.getExistingDirectory(
            self, "Save Project Folder (.cxproj)", str(self.ensure_output_dir())
        )
        if chosen:
            target = Path(chosen)
            if not target.name.endswith(".cxproj"):
                target = target / "project.cxproj"
            self.save_project_to(target)

    def _on_open_project_clicked(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self, "Open Project Folder (.cxproj)", str(self._output_dir)
        )
        if chosen:
            self.open_project_path(chosen)

    def _on_export_bundle_clicked(self) -> None:
        if not self.controller.is_open:
            return
        default_bundle = str(self.ensure_output_dir() / "project.cxpz")
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Project Bundle (.cxpz)",
            default_bundle,
            "Comix Bundle (*.cxpz)",
        )
        if file_path:
            self.export_bundle_to(file_path)

    def _on_export_all_clicked(self) -> None:
        if (
            not self.controller.is_open
            or self.controller.manifest is None
            or not self.controller.manifest.segments
        ):
            return
        chosen = QFileDialog.getExistingDirectory(
            self, "Export All Segment Pieces to Folder", str(self.ensure_output_dir())
        )
        if chosen:
            self.export_all_to(chosen)

    def _on_import_folder_clicked(self) -> None:
        if not self.controller.is_open:
            return
        chosen = QFileDialog.getExistingDirectory(
            self, "Import Edited Pieces from Folder", str(self._output_dir)
        )
        if chosen:
            self.import_batch_folder(chosen, modal=True)

    def _on_rebuild_clicked(self) -> None:
        if not self.controller.is_open:
            return
        self.trigger_rebuild(modal=True)

    def _on_export_piece_clicked(self) -> None:
        if not self._selected_id:
            return
        default_path = str(self.ensure_output_dir() / f"{self._selected_id}.png")
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            f"Export Piece {self._selected_id}",
            default_path,
            "PNG Image (*.png)",
        )
        if file_path:
            self.export_piece_to(file_path, seg_id=self._selected_id)

    def _on_edit_in_krita_clicked(self) -> None:
        if not self._selected_id:
            return
        krita_exe = detect_krita_path()
        if krita_exe is None:
            self.show_error(
                "Krita was not found in B:\\apps\\Krita, Program Files, AppData, or PATH. "
                "Install Krita or use 'Export piece' and 'Replace…' with your editor."
            )
            return
        target_piece = self.ensure_output_dir() / f"{self._selected_id}.png"
        piece_path = self.export_piece_to(out_path=target_piece, seg_id=self._selected_id)
        if piece_path is None:
            return
        seg_id = self._selected_id
        watcher = self._piece_watchers.get(seg_id)
        if watcher is None:
            watcher = PieceFileWatcher(parent=self)
            watcher.file_saved.connect(
                lambda saved_p, sid=seg_id: self._on_watched_piece_saved(sid, saved_p)
            )
            self._piece_watchers[seg_id] = watcher
        watcher.watch(piece_path)

        try:
            launch_krita(krita_exe, piece_path)
            self.toast.show_toast(f"Opened {piece_path.name} in Krita (watching for saves)")
        except OSError as exc:
            self.show_error(f"Could not start Krita ({krita_exe}): {exc}")

    def _on_watched_piece_saved(self, seg_id: str, saved_path: str) -> None:
        if not self.controller.is_open:
            return
        try:
            seg = self.controller.get_segment(seg_id)
        except ComixError:
            return
        if seg.state == SegmentState.EXPORTED:
            seg.state = SegmentState.EDITED
            self.controller.persist_manifest()
            self._sync_segments_ui()
        self.trigger_replace_dialog(saved_path, seg_id=seg_id, modal=True)

    def _on_replace_clicked(self) -> None:
        if not self._selected_id:
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            f"Replace Piece {self._selected_id}",
            str(self._output_dir),
            "PNG Image (*.png)",
        )
        if file_path:
            self.trigger_replace_dialog(file_path, seg_id=self._selected_id, modal=True)

    def _on_export_image_clicked(self) -> None:
        if not self.controller.is_open:
            return
        if self._workspace_mode == "fog" and self.controller.base_raster is not None:
            self._on_fog_export_final_clicked()
            return
        stem = "exported"
        if (
            self.controller.manifest is not None
            and self.controller.manifest.base is not None
            and self.controller.manifest.base.source_filename
        ):
            stem = f"{Path(self.controller.manifest.base.source_filename).stem}_edited"
        default_out = str(self.ensure_output_dir() / f"{stem}.png")
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Composite Image",
            default_out,
            "PNG Image (*.png)",
        )
        if file_path:
            self.export_image_async(file_path)

    def _on_viewport_cursor_info(
        self,
        px: int,
        py: int,
        rgba: tuple[int, int, int, int] | None,
    ) -> None:
        if rgba is None:
            self.cursor_label.setText("Cursor: (—, —)")
            self.rgba_label.setText("RGBA: (—, —, —, —)")
        else:
            self.cursor_label.setText(f"Cursor: ({px}, {py})")
            self.rgba_label.setText(f"RGBA: ({rgba[0]}, {rgba[1]}, {rgba[2]}, {rgba[3]})")

    def _on_viewport_zoom_changed(self, zoom: float) -> None:
        pct = zoom * 100.0
        if abs(pct - round(pct)) < 0.05:
            self.zoom_label.setText(f"Zoom: {int(round(pct))}%")
        else:
            self.zoom_label.setText(f"Zoom: {pct:.1f}%")

    def _on_viewport_rect_drawn(self, rect: RectI) -> None:
        if self._workspace_mode == "fog":
            self.apply_fog_shape("rect", rect.to_dict())
            return
        self.add_rect_segment(rect)

    def _on_viewport_shape_drawn(
        self,
        kind: SegmentKind,
        geometry: dict[str, Any],
    ) -> None:
        if self._workspace_mode == "fog":
            kind_map = {
                SegmentKind.ELLIPSE: "ellipse",
                SegmentKind.POLYGON: "polygon",
                SegmentKind.FREEHAND: "freehand",
            }
            fog_kind = kind_map.get(kind)
            if fog_kind is not None:
                self.apply_fog_shape(fog_kind, geometry)
            return
        self.add_vector_segment(kind, geometry)

    def _on_viewport_fog_brush_stroke(
        self,
        points: list[tuple[float, float]],
        radius_px: float,
        erase: bool,
    ) -> None:
        self.apply_fog_brush(points, radius_px, erase=erase)

    def _on_viewport_fog_live_stroke_finished(
        self,
        prev_mask: np.ndarray,
        new_mask: np.ndarray,
        label: str,
        operation: dict[str, Any],
        dirty_rect: RectI | None,
    ) -> None:
        """Commit an already-rendered live stroke with zero mipmap rebuild and zero lag."""
        if not self.controller.is_open or self.controller.base_raster is None:
            return
        self.dismiss_error()
        self.controller.commit_fog_mask_direct(
            prev_mask,
            new_mask,
            label=label,
            operation=operation,
            dirty_hint=dirty_rect,
        )
        # If an edited background is loaded, update ONLY the dirty rect of the underlay
        if self.controller.fog_edited_bg is not None and dirty_rect is not None:
            self.viewport.update_region(dirty_rect, self.controller.get_fog_underlay_raster())
        self._sync_fog_panel_ui()
        self._refresh_action_states()

    def _on_fog_brush_radius_step(self, direction: int) -> None:
        cur = int(self.fog_panel.brush_size_spin.value())
        step = 1 if cur < 10 else (4 if cur < 50 else 10)
        nxt = max(1, min(250, cur + (step if direction > 0 else -step)))
        self.fog_panel.brush_size_spin.setValue(nxt)

    def _on_viewport_fog_cloud_stamped(self, cx: float, cy: float, radius_px: float) -> None:
        self.apply_fog_shape("cloud", {"cx": cx, "cy": cy, "radius": radius_px})

    def _on_viewport_fog_circle_drawn(self, cx: float, cy: float, radius_px: float) -> None:
        self.apply_fog_shape("circle", {"cx": cx, "cy": cy, "radius": radius_px})

    # --- Foreground Protection / Fog Masking helpers & callbacks ---

    def _sync_fog_panel_ui(self) -> None:
        has_base = self.controller.is_open and self.controller.base_raster is not None
        self.fog_panel.set_document_open(has_base)
        if not has_base or self.controller.manifest is None:
            self.fog_panel.sync_mask_list([], None)
            self.fog_panel.sync_state(
                protected_px=0,
                total_px=0,
                has_edited_bg=False,
                fog_visible=True,
                view_mode="fog_preview",
                blend_enabled=False,
                blend_radius_px=0,
            )
            return
        cw = self.controller.manifest.canvas.width
        ch = self.controller.manifest.canvas.height
        entries = self.controller.get_fog_mask_entries()
        self.fog_panel.sync_mask_list(entries, self.controller.selected_fog_mask_id)
        combined = self.controller.fog_mask
        protected_px = int(np.count_nonzero(combined)) if combined is not None else 0
        self.fog_panel.sync_state(
            protected_px=protected_px,
            total_px=cw * ch,
            has_edited_bg=self.controller.fog_edited_bg is not None,
            fog_visible=self.controller.fog_visible,
            view_mode=self.controller.fog_view_mode,
            blend_enabled=self.controller.fog_blend_enabled,
            blend_radius_px=self.controller.fog_blend_radius_px,
        )

    def _refresh_fog_display(
        self,
        *,
        fit: bool = False,
        underlay_changed: bool = False,
        dirty_rect: RectI | None = None,
    ) -> None:
        if not self.controller.is_open or self.controller.base_raster is None:
            return
        entries = self.controller.get_fog_mask_entries()
        cw = self.controller.manifest.canvas.width if self.controller.manifest else 0
        ch = self.controller.manifest.canvas.height if self.controller.manifest else 0
        if not entries:
            self.controller.ensure_fog_mask()
            entries = self.controller.get_fog_mask_entries()
        sel_id = self.controller.selected_fog_mask_id
        sel_entry = next((e for e in entries if e.id == sel_id), None)
        if sel_entry is not None:
            primary_mask = self.controller.get_fog_mask_array(sel_entry.id)
            primary_active = bool(sel_entry.active)
        else:
            primary_mask = np.zeros((ch, cw), dtype=np.uint8)
            primary_active = False
        secondary_mask = self.controller.get_other_active_fog_masks_union(
            exclude_id=sel_entry.id if sel_entry else None
        )

        if self._workspace_mode == "fog":
            need_full_underlay = (
                fit
                or underlay_changed
                or not self.viewport.has_raster
                or self.viewport.canvas_size != (cw, ch)
            )
            if need_full_underlay:
                self.viewport.set_raster(self.controller.get_fog_underlay_raster(), fit=fit)
            elif self.controller.fog_edited_bg is not None:
                if dirty_rect is not None:
                    self.viewport.update_region(
                        dirty_rect, self.controller.get_fog_underlay_raster()
                    )
                else:
                    self.viewport.set_raster(self.controller.get_fog_underlay_raster(), fit=False)
            self.viewport.set_fog_overlay(
                primary_mask,
                view_mode=self.controller.fog_view_mode,
                fog_visible=self.controller.fog_visible,
                dirty_rect=dirty_rect if not need_full_underlay else None,
                secondary_mask=secondary_mask,
                primary_active=primary_active,
            )
        self._sync_fog_panel_ui()
        self._refresh_action_states()

    def _on_fog_add_mask_clicked(self) -> None:
        if not self.controller.is_open or self.controller.base_raster is None:
            return
        self.dismiss_error()
        entry = self.controller.add_fog_mask()
        self._refresh_fog_display(fit=False)
        self.toast.show_toast(f"Created {entry.name}")

    def _on_fog_mask_selected(self, mask_id: str) -> None:
        if not self.controller.is_open or self.controller.base_raster is None:
            return
        try:
            self.controller.select_fog_mask(mask_id)
        except ComixError as err:
            self.show_comix_error(err)
            return
        self._refresh_fog_display(fit=False)

    def _on_fog_mask_active_toggled(self, mask_id: str, active: bool) -> None:
        if not self.controller.is_open or self.controller.base_raster is None:
            return
        try:
            entry = self.controller.set_fog_mask_active(mask_id, active)
        except ComixError as err:
            self.show_comix_error(err)
            return
        self._refresh_fog_display(fit=False)
        state_s = "activated" if active else "deactivated"
        self.toast.show_toast(f"{entry.name} {state_s}")

    def _on_fog_mask_renamed(self, mask_id: str, new_name: str) -> None:
        if not self.controller.is_open or self.controller.base_raster is None:
            return
        try:
            entry = self.controller.rename_fog_mask(mask_id, new_name)
        except ComixError as err:
            self.show_comix_error(err)
            return
        self._sync_fog_panel_ui()
        self._refresh_action_states()
        self.toast.show_toast(f"Renamed fog mask to '{entry.name}'")

    def _on_fog_mask_deleted(self, mask_id: str) -> None:
        if not self.controller.is_open or self.controller.base_raster is None:
            return
        try:
            self.controller.delete_fog_mask(mask_id)
        except ComixError as err:
            self.show_comix_error(err)
            return
        self._refresh_fog_display(fit=False)
        self.toast.show_toast("Deleted fog mask (Ctrl+Z to undo)")

    def apply_fog_brush(
        self,
        points: list[tuple[float, float]] | list[list[float]],
        radius_px: float,
        *,
        erase: bool = False,
    ) -> bool:
        if not self.controller.is_open or self.controller.base_raster is None:
            return False
        self.dismiss_error()
        try:
            self.controller.apply_fog_brush(points, radius_px, erase=erase)
        except ComixError as err:
            self.show_comix_error(err)
            return False
        self._refresh_fog_display(fit=False)
        return True

    def apply_fog_shape(
        self,
        kind: str,
        geometry: dict[str, Any],
        *,
        erase: bool = False,
    ) -> bool:
        if not self.controller.is_open or self.controller.base_raster is None:
            return False
        self.dismiss_error()
        try:
            self.controller.apply_fog_shape(kind, geometry, erase=erase)
        except ComixError as err:
            self.show_comix_error(err)
            return False
        self._refresh_fog_display(fit=False)
        return True

    def _on_fog_brush_size_changed(self, radius_px: int) -> None:
        self.viewport.set_fog_brush_radius(float(radius_px))

    def _on_fog_morph_requested(self, delta_px: int) -> None:
        if not self.controller.is_open or self.controller.base_raster is None:
            return
        self.dismiss_error()
        try:
            self.controller.morph_fog_mask(delta_px)
        except ComixError as err:
            self.show_comix_error(err)
            return
        self._refresh_fog_display(fit=False)
        verb = "Expanded" if delta_px > 0 else "Contracted"
        self.toast.show_toast(f"{verb} protection mask by {abs(delta_px)} px")

    def _on_fog_auto_mask_requested(self, sensitivity: float) -> None:
        if not self.controller.is_open or self.controller.base_raster is None:
            return
        self.dismiss_error()
        try:
            mask = self.controller.auto_segment_fog_subject(sensitivity=sensitivity)
        except ComixError as err:
            self.show_comix_error(err)
            return
        self._refresh_fog_display(fit=False)
        px = int(np.count_nonzero(mask))
        self.toast.show_toast(
            f"Auto-masked {px:,} px (offline heuristic; refine fine edges with Brush/Eraser)"
        )

    def _on_fog_clear_mask_requested(self) -> None:
        if not self.controller.is_open or self.controller.base_raster is None:
            return
        self.dismiss_error()
        self.controller.clear_fog_mask()
        self._refresh_fog_display(fit=False)
        self.toast.show_toast("Cleared foreground protection mask")

    def _on_fog_visibility_changed(self, visible: bool) -> None:
        if not self.controller.is_open or self.controller.base_raster is None:
            return
        self.controller.set_fog_visible(visible)
        self._refresh_fog_display(
            fit=False,
            underlay_changed=(self.controller.fog_edited_bg is not None),
        )

    def _on_fog_view_mode_changed(self, view_mode: str) -> None:
        if not self.controller.is_open or self.controller.base_raster is None:
            return
        try:
            self.controller.set_fog_view_mode(view_mode)
        except ComixError as err:
            self.show_comix_error(err)
            return
        self._refresh_fog_display(
            fit=False,
            underlay_changed=(self.controller.fog_edited_bg is not None),
        )

    def _on_fog_boundary_mode_changed(self, enabled: bool, radius_px: int) -> None:
        if not self.controller.is_open or self.controller.base_raster is None:
            return
        self.controller.set_fog_blending(enabled, radius_px)
        self._refresh_fog_display(
            fit=False,
            underlay_changed=(self.controller.fog_edited_bg is not None),
        )

    def _fog_default_stem(self) -> str:
        if (
            self.controller.manifest is not None
            and self.controller.manifest.base is not None
            and self.controller.manifest.base.source_filename
        ):
            return Path(self.controller.manifest.base.source_filename).stem
        return "canvas"

    def _resolve_panel_fog_export_args(self) -> tuple[str, list[str] | None]:
        scope = self.fog_panel.export_scope()
        if scope == "multi":
            ids = self.fog_panel.highlighted_mask_ids()
            if ids:
                return "multi", ids
            return "selected", None
        return scope, None

    def export_fog_masked_to(
        self,
        out_path: Path | str,
        *,
        scope: str = "active",
        mask_ids: list[str] | None = None,
    ) -> Path | None:
        self.dismiss_error()
        try:
            saved = self.controller.export_fog_masked_image(
                out_path, scope=scope, mask_ids=mask_ids
            )
        except ComixError as err:
            self.show_comix_error(err)
            return None
        self.toast.show_toast(f"Exported opaque-white fog-masked PNG to {saved.name}")
        return saved

    def export_fog_final_to(self, out_path: Path | str) -> Path | None:
        self.dismiss_error()
        try:
            saved = self.controller.export_fog_reconstructed_image(out_path)
        except ComixError as err:
            self.show_comix_error(err)
            return None
        self.toast.show_toast(f"Exported final reconstructed PNG to {saved.name}")
        return saved

    def _on_fog_export_masked_clicked(self) -> None:
        if not self.controller.is_open or self.controller.base_raster is None:
            return
        default_out = str(self.ensure_output_dir() / f"{self._fog_default_stem()}_fog_masked.png")
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Opaque-White Masked PNG",
            default_out,
            "PNG Image (*.png)",
        )
        if file_path:
            scope, ids = self._resolve_panel_fog_export_args()
            self.export_fog_masked_to(file_path, scope=scope, mask_ids=ids)

    def _on_fog_edit_krita_clicked(self) -> None:
        if not self.controller.is_open or self.controller.base_raster is None:
            return
        krita_exe = detect_krita_path()
        if krita_exe is None:
            self.show_error(
                "Krita was not found in B:\\apps\\Krita, Program Files, AppData, or PATH. "
                "Use 'Export opaque-white masked PNG' and 'Reimport edited background…'."
            )
            return
        target = self.ensure_output_dir() / f"{self._fog_default_stem()}_fog_masked.png"
        scope, ids = self._resolve_panel_fog_export_args()
        saved = self.export_fog_masked_to(target, scope=scope, mask_ids=ids)
        if saved is None:
            return
        if self._fog_watcher is None:
            self._fog_watcher = PieceFileWatcher(parent=self)
            self._fog_watcher.file_saved.connect(self._on_watched_fog_bg_saved)
        self._fog_watcher.watch(saved)
        try:
            launch_krita(krita_exe, saved)
            self.toast.show_toast(
                f"Opened {saved.name} in Krita (watching for background saves)"
            )
        except OSError as exc:
            self.show_error(f"Could not start Krita ({krita_exe}): {exc}")

    def _on_watched_fog_bg_saved(self, saved_path: str) -> None:
        if not self.controller.is_open or self.controller.base_raster is None:
            return
        self.trigger_fog_reimport_dialog(saved_path, modal=True)

    def prepare_fog_reimport_dialog(
        self,
        png_path: Path | str,
        *,
        export_id: str | None = None,
    ) -> tuple[FogReimportDialog, CanonicalRaster] | None:
        if not self.controller.is_open or self.controller.base_raster is None:
            return None
        self.dismiss_error()
        src = Path(png_path)
        try:
            decoded = self.controller.codec.decode_image(src)
            candidate, stats, prot_mask, resolved_exp_id = (
                self.controller.prepare_fog_background_raster_reimport(
                    decoded, src.name, export_id=export_id
                )
            )
        except ComixError as err:
            self.show_comix_error(err)
            return None

        from comix_imgedit.core.fog_mask import reconstruct_with_fog_protection

        before = self.controller.get_fog_reconstructed_raster()
        after = reconstruct_with_fog_protection(
            self.controller.base_raster.data,
            candidate.data,
            prot_mask,
            blend_enabled=self.controller.fog_blend_enabled,
            blend_radius_px=self.controller.fog_blend_radius_px,
        )
        dlg = FogReimportDialog(
            before_raster=before,
            after_raster=after,
            stats=stats,
            source_name=src.name,
            blend_enabled=self.controller.fog_blend_enabled,
            blend_radius_px=self.controller.fog_blend_radius_px,
            parent=self,
        )

        def _apply_bg() -> None:
            try:
                self.controller.apply_fog_background_reimport(
                    candidate, src.name, export_id=resolved_exp_id
                )
            except ComixError as exc:
                self.show_comix_error(exc)
                return
            self._refresh_fog_display(fit=False, underlay_changed=True)
            self.toast.show_toast(
                f"Applied edited background from {src.name} "
                f"({stats.changed_background_px:,} bg px updated; "
                f"{stats.protected_px:,} protected FG px preserved)"
            )

        dlg.accepted.connect(_apply_bg)
        self.last_fog_reimport_dialog = dlg
        return dlg, candidate

    def trigger_fog_reimport_dialog(
        self,
        png_path: Path | str,
        *,
        modal: bool = True,
        export_id: str | None = None,
    ) -> FogReimportDialog | bool | None:
        prepared = self.prepare_fog_reimport_dialog(png_path, export_id=export_id)
        if prepared is None:
            return False if modal else None
        dlg, _cand = prepared
        if modal:
            code = dlg.exec()
            return code == int(QDialog.DialogCode.Accepted)
        dlg.show()
        return dlg

    def open_fog_background_in_resizer(
        self,
        png_path: Path | str,
        *,
        export_id: str | None = None,
    ) -> bool:
        """Load an edited background PNG into Segment Resizer in Full Canvas · Fog BG mode."""
        if not self.controller.is_open or self.controller.base_raster is None:
            return False
        self.dismiss_error()
        src = Path(png_path)
        try:
            decoded = self.controller.codec.decode_image(src)
        except ComixError as err:
            self.show_comix_error(err)
            return False
        prot_mask, resolved_exp_id, _ = self.controller.resolve_fog_reimport_protection(
            decoded, export_id=export_id
        )
        assert self.controller.manifest is not None
        self.segment_resizer.sync_fog_context(
            canvas_size=(
                self.controller.manifest.canvas.width,
                self.controller.manifest.canvas.height,
            ),
            base_raster=self.controller.base_raster.data,
            protection_mask=prot_mask,
            blend_enabled=self.controller.fog_blend_enabled,
            blend_radius_px=self.controller.fog_blend_radius_px,
        )
        self._sync_resizer_segments()
        self.segment_resizer.set_target_fog_background(export_id=resolved_exp_id)
        self.segment_resizer.set_source_image(decoded, src)
        self.set_workspace_mode("resizer")
        self.toast.show_toast(
            f"Opened {src.name} ({decoded.width}×{decoded.height} px) in Segment Resizer "
            "for Fog Background resizing"
        )
        return True

    def _on_fog_resize_reimport_clicked(self) -> None:
        if not self.controller.is_open or self.controller.base_raster is None:
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose Edited Background to Resize & Reimport",
            str(self._output_dir),
            "Images (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff)",
        )
        if file_path:
            self.open_fog_background_in_resizer(file_path)

    def _on_fog_reimport_bg_clicked(self) -> None:
        if not self.controller.is_open or self.controller.base_raster is None:
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Reimport Edited Background PNG",
            str(self._output_dir),
            "PNG Image (*.png)",
        )
        if not file_path:
            return
        src = Path(file_path)
        try:
            self.controller.prepare_fog_background_reimport(src)
        except ComixError as err:
            if err.code == ErrorCode.E_SIZE_MISMATCH and "actual_width" in err.details:
                ans = QMessageBox.question(
                    self,
                    "Background Dimensions Differ — Resize in Segment Resizer?",
                    f"{err.message}\n\n"
                    "Comix Fix never silently crops or stretches backgrounds.\n"
                    "Open this file in Segment Resizer to resize it to the exact original "
                    "canvas dimensions with preview and aspect-ratio controls?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                )
                if ans == QMessageBox.StandardButton.Yes:
                    self.open_fog_background_in_resizer(src)
                else:
                    self.show_comix_error(err)
                return
            self.show_comix_error(err)
            return
        self.trigger_fog_reimport_dialog(src, modal=True)

    def _on_fog_export_final_clicked(self) -> None:
        if not self.controller.is_open or self.controller.base_raster is None:
            return
        default_out = str(self.ensure_output_dir() / f"{self._fog_default_stem()}_fog_final.png")
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Final Reconstructed PNG",
            default_out,
            "PNG Image (*.png)",
        )
        if file_path:
            self.export_fog_final_to(file_path)

    def _on_viewport_cut_drawn(
        self,
        seg_id: str,
        polyline: list[tuple[float, float]],
    ) -> None:
        self.cut_segment(seg_id, polyline)

    def _on_viewport_rect_modified(self, seg_id: str, new_rect: RectI) -> None:
        self.dismiss_error()
        try:
            self.controller.update_draft_rect(seg_id, new_rect)
        except ComixError as err:
            self.show_comix_error(err, also_inspector=True)
            return
        self._selected_id = seg_id
        self._sync_segments_ui()

    def _on_inspector_rect_committed(self, seg_id: str, rect: RectI) -> None:
        self.dismiss_error()
        try:
            if seg_id:
                seg = self.controller.update_draft_rect(seg_id, rect)
            else:
                seg = self.controller.add_rect_segment(rect)
        except ComixError as err:
            self.show_comix_error(err, also_inspector=True)
            return
        self._selected_id = seg.id
        self._sync_segments_ui()
        self._refresh_action_states()

    def _on_inspector_duplicate_requested(self, seg_id: str) -> None:
        self.dismiss_error()
        try:
            dup = self.controller.duplicate_as_new_segment(seg_id)
        except ComixError as err:
            self.show_comix_error(err, also_inspector=True)
            return
        self._selected_id = dup.id
        self._sync_segments_ui()
        self._refresh_action_states()
        self.toast.show_toast(f"Duplicated {seg_id} as draft {dup.id}")

    def _on_inspector_z_order_changed(self, seg_id: str, delta: int) -> None:
        self.move_segment_z(seg_id, delta)

    def _on_inspector_delete_requested(self, seg_ids: list[str]) -> None:
        self.delete_segments_by_ids(seg_ids)

    def _on_inspector_delete_all_requested(self) -> None:
        self.delete_all_segments()

    def _on_canvas_segment_delete(self, seg_id: str) -> None:
        self.delete_segments_by_ids([seg_id])

    def delete_all_segments(
        self,
        *,
        keep_replacement_pixels: bool | None = None,
    ) -> list[str]:
        """Delete all segments at once, choosing to keep edited pixels or revert to original."""
        if (
            not self.controller.is_open
            or self.controller.manifest is None
            or not self.controller.manifest.segments
        ):
            return []
        all_ids = [s.id for s in self.controller.manifest.segments]
        return self.delete_segments_by_ids(
            all_ids,
            keep_replacement_pixels=keep_replacement_pixels,
            delete_all=True,
        )

    def delete_segments_by_ids(
        self,
        seg_ids: list[str],
        *,
        keep_replacement_pixels: bool | None = None,
        delete_all: bool = False,
    ) -> list[str]:
        """Delete one or more segments with explicit handling when replacements exist."""
        if not self.controller.is_open or self.controller.manifest is None or not seg_ids:
            return []
        self.dismiss_error()
        valid_segs: list[SegmentRecord] = []
        seen: set[str] = set()
        for sid in seg_ids:
            seg = self.controller.manifest.get_segment(sid)
            if seg is not None and seg.id not in seen:
                seen.add(seg.id)
                valid_segs.append(seg)
        if not valid_segs:
            return []

        replaced_ids = [s.id for s in valid_segs if s.content.current is not None]
        keep_flag = False
        if keep_replacement_pixels is not None:
            keep_flag = bool(keep_replacement_pixels)
        elif replaced_ids or delete_all:
            dlg = DeleteSegmentsDialog(
                total_count=len(valid_segs),
                replaced_ids=replaced_ids,
                delete_all=delete_all,
                parent=self,
            )
            if dlg.exec() != int(QDialog.DialogCode.Accepted) or dlg.choice is None:
                return []
            keep_flag = dlg.choice == "keep"

        try:
            removed = self.controller.delete_segments(
                [s.id for s in valid_segs],
                keep_replacement_pixels=keep_flag,
            )
        except ComixError as err:
            self.show_comix_error(err)
            return []

        for rid in removed:
            w = self._piece_watchers.pop(rid, None)
            if w is not None:
                w.stop()

        if self._selected_id in seen:
            rem_segs = self.controller.manifest.segments
            self._selected_id = rem_segs[-1].id if rem_segs else None
        if self.controller.composite_raster is not None and self._workspace_mode != "fog":
            self.viewport.set_raster(self.controller.composite_raster, fit=False)
        self._sync_segments_ui()
        self._refresh_action_states()
        if delete_all:
            if replaced_ids and keep_flag:
                mode_note = " (kept edited/replaced image)"
            elif replaced_ids:
                mode_note = " (reverted replaced segments to original)"
            else:
                mode_note = ""
            self.toast.show_toast(
                f"Deleted all {len(removed)} segment(s){mode_note} (Ctrl+Z to undo)"
            )
        else:
            mode_note = " (kept edited pixels)" if (replaced_ids and keep_flag) else ""
            self.toast.show_toast(
                f"Deleted {len(removed)} segment(s){mode_note} (Ctrl+Z to undo)"
            )
        return removed

    def _on_segment_selected(self, seg_id: str) -> None:
        self._selected_id = seg_id or None
        self.inspector.clear_inline_error()
        self._sync_segments_ui()
        self._refresh_action_states()

    # --- Segment Resizer tab workflows ---

    def _sync_resizer_segments(self) -> None:
        if not hasattr(self, "segment_resizer"):
            return
        if not self.controller.is_open or self.controller.manifest is None:
            self.segment_resizer.sync_fog_context(
                canvas_size=None, base_raster=None, protection_mask=None
            )
            self.segment_resizer.sync_segments([], None, masks={})
            return
        cw = self.controller.manifest.canvas.width
        ch = self.controller.manifest.canvas.height
        if self.controller.base_raster is not None:
            prot_mask, _exp_id, _ = self.controller.resolve_fog_reimport_protection(
                self.segment_resizer.source_raster,
                export_id=self.segment_resizer.pending_fog_export_id,
            )
            self.segment_resizer.sync_fog_context(
                canvas_size=(cw, ch),
                base_raster=self.controller.base_raster.data,
                protection_mask=prot_mask,
                blend_enabled=self.controller.fog_blend_enabled,
                blend_radius_px=self.controller.fog_blend_radius_px,
            )
        else:
            self.segment_resizer.sync_fog_context(
                canvas_size=None, base_raster=None, protection_mask=None
            )
        self.segment_resizer.sync_segments(
            self.controller.manifest.segments,
            self._selected_id,
            masks=self.controller.masks,
        )

    def apply_resizer_as_fog_background(self, export_id: str | None = None) -> bool:
        """Apply the Segment Resizer's full-canvas resized output as the Fog edited background."""
        if not self.controller.is_open or self.controller.base_raster is None:
            self.show_error(
                "Open a base image before applying a Fog Background.",
                ErrorCode.E_UNKNOWN_ID,
            )
            return False
        res = self.segment_resizer.last_result
        if res is None:
            self.show_error(
                "Import an external background image before applying.",
                ErrorCode.E_CORRUPT_FILE,
            )
            return False

        self.dismiss_error()
        src_name = (
            self.segment_resizer.source_path.name
            if self.segment_resizer.source_path is not None
            else "resized_fog_bg.png"
        )
        src_raster = self.segment_resizer.source_raster
        candidate = CanonicalRaster(
            data=np.ascontiguousarray(res.raster, dtype=np.uint8),
            icc_profile=src_raster.icc_profile if src_raster is not None else None,
            text_metadata=dict(src_raster.text_metadata) if src_raster is not None else {},
        )
        try:
            self.controller.apply_fog_background_reimport(
                candidate,
                src_name,
                export_id=export_id or self.segment_resizer.pending_fog_export_id,
            )
        except ComixError as err:
            self.show_comix_error(err)
            return False

        # Reveal preserved foreground over resized background cleanly on Fog Mask tab
        self.controller.set_fog_visible(False)
        self.controller.set_fog_view_mode("reconstructed")
        if self.segment_resizer.return_after_replace_check.isChecked():
            self.set_workspace_mode("fog")
        self._refresh_fog_display(fit=False, underlay_changed=True)
        self.toast.show_toast(
            f"Applied resized Fog Background ({res.target_width}×{res.target_height} px) "
            "— protected foreground preserved (Ctrl+Z to undo)"
        )
        return True

    def _on_resizer_segment_chosen(self, seg_id: str) -> None:
        if seg_id and seg_id != self._selected_id:
            self._selected_id = seg_id
            self._sync_segments_ui()
            self._refresh_action_states()

    def import_resizer_image(
        self,
        path: Path | str,
        *,
        confirm_16bit_downconvert: bool = False,
        show_toast: bool = True,
    ) -> bool:
        """Decode an external PNG/JPEG into canonical RGBA8 and load it into Segment Resizer."""
        self.dismiss_error()
        src = Path(path)
        try:
            decoded = self.controller.codec.decode_image(
                src, confirm_16bit_downconvert=confirm_16bit_downconvert
            )
        except ComixError as err:
            self.show_comix_error(err)
            return False
        self.segment_resizer.set_source_image(decoded, src)
        if show_toast:
            self.toast.show_toast(
                f"Loaded {src.name} ({decoded.width}×{decoded.height} px) in Segment Resizer"
            )
        return True

    def import_resizer_folder(self, folder_path: Path | str) -> list[object]:
        """Scan a folder for images, list them in Segment Resizer, and match segment names/IDs."""
        from comix_imgedit.core.resizer import list_folder_images

        self.dismiss_error()
        folder = Path(folder_path)
        try:
            image_paths = list_folder_images(folder)
        except ComixError as err:
            self.show_comix_error(err)
            return []

        matches = self.segment_resizer.set_folder_images(folder, image_paths)
        matched = [m for m in matches if m.matched_segment_id is not None]

        # Auto-select & preview the first matched image (or first image if none matched)
        if matches:
            preview_idx = next(
                (i for i, m in enumerate(matches) if m.matched_segment_id is not None),
                0,
            )
            self.segment_resizer.folder_list.setCurrentRow(preview_idx)

        if not matches:
            self.toast.show_toast(f"No supported image files found in {folder.name}")
        elif matched:
            self.toast.show_toast(
                f"Found {len(matches)} image(s) in {folder.name} — "
                f"{len(matched)} matched project segment(s)"
            )
        else:
            self.toast.show_toast(
                f"Found {len(matches)} image(s) in {folder.name} (no segment name matches)"
            )
        return list(matches)

    def _on_resizer_choose_folder_clicked(self) -> None:
        start_dir = str(self._output_dir) if self._output_dir.exists() else ""
        chosen = QFileDialog.getExistingDirectory(
            self,
            "Choose Folder of Images for Segment Resizer",
            start_dir,
        )
        if chosen:
            self.import_resizer_folder(chosen)

    def _on_resizer_folder_image_selected(self, path_str: str) -> None:
        self.import_resizer_image(path_str, show_toast=False)

    def apply_resizer_batch_replace(
        self,
        pairs: list[tuple[str, Path]] | None = None,
        *,
        confirm_16bit_downconvert: bool = False,
    ) -> list[SegmentRecord] | None:
        """Resize every matched folder image to its segment's exact size & batch-replace."""
        from comix_imgedit.core.resizer import resize_rgba8

        if not self.controller.is_open:
            self.show_error(
                "Open a base image or project before batch-replacing segments.",
                ErrorCode.E_UNKNOWN_ID,
            )
            return None

        target_pairs = (
            list(pairs) if pairs is not None else self.segment_resizer.checked_batch_matches()
        )
        if not target_pairs:
            self.show_error(
                "No matched segment images are selected for batch replacement.",
                ErrorCode.E_UNKNOWN_ID,
            )
            return None

        self.dismiss_error()
        fit_mode = self.segment_resizer.fit_mode
        resampling = self.segment_resizer.resampling_method
        anchor = self.segment_resizer.crop_anchor
        pad_rgba = self.segment_resizer.pad_rgba

        replacements: dict[str, tuple[np.ndarray, str | None]] = {}
        try:
            for seg_id, img_path in target_pairs:
                seg = self.controller.get_segment(seg_id)
                decoded = self.controller.codec.decode_image(
                    Path(img_path),
                    confirm_16bit_downconvert=confirm_16bit_downconvert,
                )
                resized = resize_rgba8(
                    decoded.data,
                    seg.export_rect.w,
                    seg.export_rect.h,
                    fit_mode=fit_mode,
                    resampling=resampling,
                    anchor=anchor,
                    pad_rgba=pad_rgba,
                )
                replacements[seg.id] = (resized.raster, Path(img_path).name)

            replaced = self.controller.apply_batch_replace(replacements)
        except ComixError as err:
            self.show_comix_error(err)
            return None

        if self.controller.composite_raster is not None:
            self.viewport.set_raster(self.controller.composite_raster, fit=False)
        if replaced:
            self._selected_id = replaced[0].id
        self._sync_segments_ui()
        self._refresh_action_states()
        if self.segment_resizer.return_after_replace_check.isChecked():
            self.set_workspace_mode("segments")
        self.toast.show_toast(
            f"Batch replaced {len(replaced)} segment(s) from folder (Ctrl+Z to undo)"
        )
        return replaced

    def _on_resizer_import_clicked(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Import External Image for Segment Resizer",
            str(self._output_dir) if self._output_dir.exists() else "",
            "Images (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff)",
        )
        if not file_path:
            return
        try:
            self.controller.codec.decode_image(Path(file_path))
        except ComixError as err:
            if err.code == ErrorCode.E_BIT_DEPTH:
                ans = QMessageBox.question(
                    self,
                    "16-bit PNG Downconversion",
                    f"{err.message}\n\nConvert 16-bit channels to 8-bit RGBA8 via rounding?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                )
                if ans == QMessageBox.StandardButton.Yes:
                    self.import_resizer_image(file_path, confirm_16bit_downconvert=True)
                return
        self.import_resizer_image(file_path)

    def save_resized_image_to(self, out_path: Path | str) -> Path | None:
        """Save the current Segment Resizer output as a lossless RGBA8 PNG."""
        res = self.segment_resizer.last_result
        if res is None:
            self.show_error(
                "Import an external image before saving.", ErrorCode.E_CORRUPT_FILE
            )
            return None
        self.dismiss_error()
        target = Path(out_path)
        icc = (
            self.segment_resizer.source_raster.icc_profile
            if self.segment_resizer.source_raster is not None
            else None
        )
        try:
            self.controller.codec.save_png(res.raster, target, icc_profile=icc)
        except ComixError as err:
            self.show_comix_error(err)
            return None
        self.toast.show_toast(
            f"Saved resized PNG ({res.target_width}×{res.target_height} px) to {target.name}"
        )
        return target

    def _on_resizer_save_clicked(self) -> None:
        res = self.segment_resizer.last_result
        if res is None:
            return
        stem = (
            self.segment_resizer.source_path.stem
            if self.segment_resizer.source_path is not None
            else "resized"
        )
        seg_id = self.segment_resizer.target_segment_id
        fname = (
            f"{seg_id}_{stem}_{res.target_width}x{res.target_height}.png"
            if seg_id
            else f"{stem}_{res.target_width}x{res.target_height}.png"
        )
        default_out = str(self.ensure_output_dir() / fname)
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Resized PNG",
            default_out,
            "PNG Image (*.png)",
        )
        if file_path:
            self.save_resized_image_to(file_path)

    def apply_resizer_to_segment(self, seg_id: str | None = None) -> SegmentRecord | None:
        """Immediately replace a project segment using the current resized image (undoable)."""
        if not self.controller.is_open:
            self.show_error(
                "Open a base image or project before replacing a segment.",
                ErrorCode.E_UNKNOWN_ID,
            )
            return None
        target_id = seg_id or self.segment_resizer.target_segment_id or self._selected_id
        if not target_id:
            self.show_error("Select a segment to replace.", ErrorCode.E_UNKNOWN_ID)
            return None
        res = self.segment_resizer.last_result
        if res is None:
            self.show_error(
                "Import an external image before replacing the segment.",
                ErrorCode.E_CORRUPT_FILE,
            )
            return None

        self.dismiss_error()
        src_name = (
            self.segment_resizer.source_path.name
            if self.segment_resizer.source_path is not None
            else f"{target_id}_resized.png"
        )
        try:
            seg = self.controller.apply_replace(target_id, res.raster, source_name=src_name)
        except ComixError as err:
            self.show_comix_error(err)
            return None

        if self.controller.composite_raster is not None:
            self.viewport.update_region(seg.export_rect, self.controller.composite_raster)
        self._selected_id = seg.id
        self._sync_segments_ui()
        self._refresh_action_states()
        if self.segment_resizer.return_after_replace_check.isChecked():
            self.set_workspace_mode("segments")
        self.toast.show_toast(
            f"Replaced {seg.id} with resized {src_name} "
            f"({res.target_width}×{res.target_height} px)"
        )
        return seg

    # --- Obfuscate / Reverse (Transform & Scramble) tab workflows ---

    def _sync_obfuscate_canvas(self) -> None:
        if not hasattr(self, "obfuscate_tab"):
            return
        if not self.controller.is_open or self.controller.manifest is None:
            self.obfuscate_tab.sync_canvas_raster(None)
            return
        raster = (
            self.controller.composite_raster
            if self.controller.composite_raster is not None
            else (self.controller.base_raster.data if self.controller.base_raster else None)
        )
        label = (
            self.controller.manifest.base.source_filename
            if (self.controller.manifest.base and self.controller.manifest.base.source_filename)
            else "canvas"
        )
        self.obfuscate_tab.sync_canvas_raster(
            raster,
            label=label,
            icc_profile=self.controller._current_icc_profile(),
        )

    def _on_obfuscate_config_changed(self, cfg: object) -> None:
        from comix_imgedit.core.obfuscate import ObfuscateConfig

        if isinstance(cfg, ObfuscateConfig):
            self._settings.setValue(_SETTINGS_KEY_OBFUSCATE_RECIPE, cfg.to_recipe_code())

    def load_obfuscate_external_image(
        self,
        path: Path | str,
        *,
        confirm_16bit_downconvert: bool = False,
    ) -> bool:
        """Load any external image into Obfuscate / Reverse (e.g. a Krita PNG to reverse)."""
        self.dismiss_error()
        src = Path(path)
        try:
            decoded = self.controller.codec.decode_image(
                src, confirm_16bit_downconvert=confirm_16bit_downconvert
            )
        except ComixError as err:
            self.show_comix_error(err)
            return False
        self.obfuscate_tab.set_external_image(decoded, src)
        self.toast.show_toast(
            f"Loaded {src.name} ({decoded.width}×{decoded.height} px) in Obfuscate / Reverse"
        )
        return True

    def _on_obfuscate_load_external_clicked(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Load External Image for Obfuscate / Reverse",
            str(self._output_dir) if self._output_dir.exists() else "",
            "Images (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff)",
        )
        if not file_path:
            return
        try:
            self.controller.codec.decode_image(Path(file_path))
        except ComixError as err:
            if err.code == ErrorCode.E_BIT_DEPTH:
                ans = QMessageBox.question(
                    self,
                    "16-bit PNG Downconversion",
                    f"{err.message}\n\nConvert 16-bit channels to 8-bit RGBA8 via rounding?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                )
                if ans == QMessageBox.StandardButton.Yes:
                    self.load_obfuscate_external_image(file_path, confirm_16bit_downconvert=True)
                return
        self.load_obfuscate_external_image(file_path)

    def export_obfuscate_png_to(self, out_path: Path | str) -> Path | None:
        """Export the live Forward or Reverse preview as a lossless native-resolution PNG."""
        out_arr = self.obfuscate_tab.output_raster
        if out_arr is None:
            self.show_error(
                "Load a main canvas or external image before exporting.",
                ErrorCode.E_CORRUPT_FILE,
            )
            return None
        self.dismiss_error()
        target = Path(out_path)
        try:
            self.controller.codec.save_png(
                out_arr,
                target,
                icc_profile=self.obfuscate_tab.active_icc_profile(),
            )
        except ComixError as err:
            self.show_comix_error(err)
            return None
        h, w = out_arr.shape[:2]
        tag = "restored" if self.obfuscate_tab.direction == "reverse" else "obfuscated"
        self.toast.show_toast(f"Exported lossless {tag} PNG ({w}×{h} px) to {target.name}")
        return target

    def _on_obfuscate_export_clicked(self) -> None:
        if self.obfuscate_tab.output_raster is None:
            return
        stem = self.obfuscate_tab.active_source_stem()
        suffix = "restored" if self.obfuscate_tab.direction == "reverse" else "obfuscated"
        default_out = str(self.ensure_output_dir() / f"{stem}_{suffix}.png")
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            f"Export {suffix.title()} Lossless PNG",
            default_out,
            "PNG Image (*.png)",
        )
        if file_path:
            self.export_obfuscate_png_to(file_path)

    def apply_obfuscate_to_main_canvas(self) -> bool:
        """Apply current Obfuscate / Reverse output to the open main canvas (undoable)."""
        if not self.controller.is_open:
            self.show_error(
                "Open a base image or project before applying to the main canvas.",
                ErrorCode.E_UNKNOWN_ID,
            )
            return False
        out_arr = self.obfuscate_tab.output_raster
        if out_arr is None:
            self.show_error(
                "No transformed image available to apply.",
                ErrorCode.E_CORRUPT_FILE,
            )
            return False
        self.dismiss_error()
        cfg = self.obfuscate_tab.current_config()
        direction = self.obfuscate_tab.direction
        lbl = f"{direction.title()} obfuscate ({cfg.to_recipe_code()})"
        try:
            self.controller.replace_base_canvas_raster(out_arr, label=lbl)
        except ComixError as err:
            self.show_comix_error(err)
            return False

        if self.controller.composite_raster is not None:
            self.viewport.set_raster(self.controller.composite_raster, fit=False)
        self._sync_segments_ui()
        self._sync_obfuscate_canvas()
        self._refresh_action_states()
        verb = "Restored" if direction == "reverse" else "Obfuscated"
        self.toast.show_toast(
            f"{verb} main canvas [{cfg.to_recipe_code()}] (Ctrl+Z to undo)"
        )
        return True

    def save_obfuscate_preset_to(self, out_path: Path | str) -> Path | None:
        from comix_imgedit.core.obfuscate import save_obfuscate_preset

        self.dismiss_error()
        try:
            saved = save_obfuscate_preset(self.obfuscate_tab.current_config(), out_path)
        except (ComixError, OSError) as err:
            if isinstance(err, ComixError):
                self.show_comix_error(err)
            else:
                self.show_error(f"Could not save preset: {err}")
            return None
        self.toast.show_toast(f"Saved transform recipe preset to {saved.name}")
        return saved

    def load_obfuscate_preset_from(self, preset_path: Path | str) -> bool:
        from comix_imgedit.core.obfuscate import load_obfuscate_preset

        self.dismiss_error()
        try:
            cfg = load_obfuscate_preset(preset_path)
        except ComixError as err:
            self.show_comix_error(err)
            return False
        self.obfuscate_tab.apply_config(cfg)
        self.toast.show_toast(f"Loaded transform recipe {cfg.to_recipe_code()}")
        return True

    def _on_obfuscate_save_preset_clicked(self) -> None:
        default_out = str(self.ensure_output_dir() / "obfuscate_recipe.json")
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Transform Recipe Preset (.json)",
            default_out,
            "JSON Preset (*.json)",
        )
        if file_path:
            self.save_obfuscate_preset_to(file_path)

    def _on_obfuscate_load_preset_clicked(self) -> None:
        start_dir = str(self._output_dir) if self._output_dir.exists() else ""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Transform Recipe Preset (.json)",
            start_dir,
            "JSON Preset (*.json)",
        )
        if file_path:
            self.load_obfuscate_preset_from(file_path)

    def _sync_segments_ui(self) -> None:
        if not self.controller.is_open or self.controller.manifest is None:
            self.viewport.set_segments([], None, masks={})
            self.inspector.refresh_segments([], selected_id=None, thumbnails={})
            self._sync_resizer_segments()
            self._sync_obfuscate_canvas()
            return

        segs = self.controller.manifest.segments
        thumbs: dict[str, np.ndarray] = {}
        for s in segs:
            thumbs[s.id] = self.controller.extract_segment_current_patch(s.id)

        self.viewport.set_segments(segs, self._selected_id, masks=self.controller.masks)
        self.viewport.set_roi(self.controller.roi)
        self.inspector.set_project_mode(self.controller.manifest.mode)
        self.inspector.set_roi_active(self.controller.roi)
        self.inspector.refresh_segments(segs, selected_id=self._selected_id, thumbnails=thumbs)
        self._sync_resizer_segments()
        self._sync_obfuscate_canvas()

    def _on_generate_clicked(self) -> None:
        if not self.controller.is_open or self.controller.manifest is None:
            return
        from comix_imgedit.ui.generator_panel import GeneratorDialog

        cw = self.controller.manifest.canvas.width
        ch = self.controller.manifest.canvas.height
        dlg = GeneratorDialog(cw, ch, active_roi=self.controller.roi, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        params = dlg.result_params()
        if not params:
            return
        gen_type = str(params.pop("type"))
        segs = self.apply_generator_params(gen_type, **params)
        if segs and dlg.should_export_all():
            self._on_export_all_clicked()

    def apply_generator_params(
        self, gen_type: str, **params
    ) -> list[SegmentRecord] | None:
        self.dismiss_error()
        for watcher in self._piece_watchers.values():
            watcher.stop()
        self._piece_watchers.clear()
        try:
            segs = self.controller.apply_generator_layout(gen_type, **params)
        except ComixError as err:
            self.show_comix_error(err)
            return None
        self._selected_id = segs[0].id if segs else None
        if self.controller.composite_raster is not None:
            self.viewport.set_raster(self.controller.composite_raster, fit=False)
        self._sync_segments_ui()
        self._refresh_action_states()
        self.toast.show_toast(f"Generated {len(segs)} partition piece(s) ({gen_type})")
        return segs

    def generate_and_export_all(
        self,
        gen_type: str,
        out_dir: Path | str,
        **params,
    ) -> list[Path] | None:
        """Generate a partition/tile layout and immediately export all created pieces."""
        segs = self.apply_generator_params(gen_type, **params)
        if not segs:
            return None
        return self.export_all_to(out_dir)

    def _on_inspector_feather_changed(self, seg_id: str, enabled: bool, radius_px: int) -> None:
        if not self.controller.is_open:
            return
        try:
            self.controller.set_segment_feather(seg_id, enabled, radius_px)
        except ComixError as err:
            self.show_comix_error(err, also_inspector=True)
            return
        if self.controller.composite_raster is not None:
            seg = self.controller.get_segment(seg_id)
            self.viewport.update_region(seg.export_rect, self.controller.composite_raster)

    def _on_inspector_margin_changed(self, seg_id: str, margin_px: int) -> None:
        if not self.controller.is_open:
            return
        try:
            self.controller.set_segment_context_margin(seg_id, margin_px)
        except ComixError as err:
            self.show_comix_error(err, also_inspector=True)
            return
        self._sync_segments_ui()

    def _on_inspector_constraints_changed(
        self, snap_edges: bool, min_size: int, max_size: int
    ) -> None:
        self.viewport.set_constraints(snap_edges=snap_edges, min_size=min_size, max_size=max_size)

    def _on_roi_toggle_requested(self) -> None:
        if not self.controller.is_open or self._selected_id is None:
            return
        seg = self.controller.get_segment(self._selected_id)
        self.controller.roi = seg.bbox
        self.viewport.set_roi(seg.bbox)
        self.inspector.set_roi_active(seg.bbox)
        self.toast.show_toast(
            f"ROI set to {seg.bbox.w}×{seg.bbox.h} at ({seg.bbox.x}, {seg.bbox.y})"
        )

    def _on_roi_clear_requested(self) -> None:
        self.controller.roi = None
        self.viewport.set_roi(None)
        self.inspector.set_roi_active(None)
        self.toast.show_toast("ROI cleared")

    def _refresh_action_states(self) -> None:
        is_open = self.controller.is_open
        has_sel = is_open and (self._selected_id is not None)
        has_segs = bool(
            is_open
            and self.controller.manifest is not None
            and len(self.controller.manifest.segments) > 0
        )

        self.export_piece_btn.setEnabled(has_sel)
        self.krita_btn.setEnabled(has_sel)
        self.replace_btn.setEnabled(has_sel)
        self.export_image_btn.setEnabled(is_open and not self._export_in_flight)
        self.undo_btn.setEnabled(is_open and self.controller.undo_stack.can_undo)
        self.redo_btn.setEnabled(is_open and self.controller.undo_stack.can_redo)

        self.save_project_btn.setEnabled(is_open)
        self.open_project_btn.setEnabled(True)
        self.export_bundle_btn.setEnabled(is_open)
        self.export_all_btn.setEnabled(has_segs)
        self.import_folder_btn.setEnabled(has_segs)
        self.generate_btn.setEnabled(is_open)
        self.rebuild_btn.setEnabled(has_segs)

    def _clear_piece_watchers(self) -> None:
        for w in self._piece_watchers.values():
            w.stop()
        self._piece_watchers.clear()
        if self._fog_watcher is not None:
            self._fog_watcher.stop()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        mime = event.mimeData()
        if mime.hasUrls():
            for url in mime.urls():
                if url.isLocalFile():
                    local = url.toLocalFile()
                    if self._workspace_mode == "resizer" and os.path.isdir(local):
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
                    if self._workspace_mode == "resizer" and os.path.isdir(local):
                        event.acceptProposedAction()
                        self.handle_dropped_file(local)
                        return
                    _, ext = os.path.splitext(local.lower())
                    if ext in SUPPORTED_DROP_EXTS:
                        event.acceptProposedAction()
                        self.handle_dropped_file(local)
                        return
        event.ignore()

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._clear_piece_watchers()
        self._thread_pool.waitForDone(3000)
        self.controller.cleanup()
        super().closeEvent(event)
