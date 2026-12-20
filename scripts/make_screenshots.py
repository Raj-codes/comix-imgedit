"""Reproducible offscreen screenshot generator for Comix ImgEdit (Phase 1 & Phase 2).

Uses ``QT_QPA_PLATFORM=offscreen`` and ``demo_comic_1280x720.png`` generated via
``scripts/make_fixtures.py`` (zero copyrighted content). When ``comix_imgedit.ui.main_window``
is not yet present in an isolated worker workspace, exits gracefully with a clear message.
When present, renders (each <= 300 KB):
1. ``docs/screenshots/main_window.png``: Main window with active selection & inspector
2. ``docs/screenshots/replace_review.png``: Replace review modal with diff heatmap
3. ``docs/screenshots/batch_segments.png``: Main window showing multiple mixed segments
   (rect, ellipse, polygon, bezier) with varied status chips (Draft, Exported, Replaced, Missing)
4. ``docs/screenshots/reconstruction_coverage.png``: ``ReconstructionDialog`` showing an incomplete
   coverage report with green/red coverage preview thumbnail
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import inspect
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform == "win32" and Path(r"C:\Windows\Fonts").is_dir():
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

MAX_SCREENSHOT_BYTES = 300 * 1024  # 300 KB budget


def _try_load_attr(module_name: str, attr_name: str) -> Any | None:
    try:
        spec = importlib.util.find_spec(module_name)
    except (ModuleNotFoundError, ValueError):
        return None
    if spec is None:
        return None
    try:
        mod = importlib.import_module(module_name)
    except Exception:
        return None
    return getattr(mod, attr_name, None)


def _save_optimized_png_under_budget(qpixmap: Any, out_path: Path) -> int:
    """Convert QPixmap -> Pillow Image and write an optimized PNG <= 300 KB."""
    import io

    from PIL import Image
    from PySide6.QtCore import QBuffer, QIODevice

    out_path.parent.mkdir(parents=True, exist_ok=True)
    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    qpixmap.save(buf, "PNG")
    raw_bytes = bytes(buf.data())
    buf.close()

    with Image.open(io.BytesIO(raw_bytes)) as pil_img:
        rgb_or_rgba = pil_img.convert("RGBA")
        # 1. Lossless optimize + compress_level=9 first
        bio = io.BytesIO()
        rgb_or_rgba.save(bio, format="PNG", optimize=True, compress_level=9)
        data = bio.getvalue()

        # 2. If still > 300 KB, quantize cleanly to 256-color palette PNG (screenshots only)
        if len(data) > MAX_SCREENSHOT_BYTES:
            quant = rgb_or_rgba.convert("RGB").quantize(
                colors=256, method=Image.Quantize.FASTOCTREE
            )
            bio2 = io.BytesIO()
            quant.save(bio2, format="PNG", optimize=True, compress_level=9)
            data = bio2.getvalue()

        # 3. Fallback downscale only if still over budget
        if len(data) > MAX_SCREENSHOT_BYTES:
            scaled = rgb_or_rgba.resize(
                (int(rgb_or_rgba.width * 0.85), int(rgb_or_rgba.height * 0.85)),
                Image.Resampling.LANCZOS,
            )
            quant2 = scaled.convert("RGB").quantize(colors=256, method=Image.Quantize.FASTOCTREE)
            bio3 = io.BytesIO()
            quant2.save(bio3, format="PNG", optimize=True, compress_level=9)
            data = bio3.getvalue()

    tmp_path = out_path.with_suffix(".tmp.png")
    tmp_path.write_bytes(data)
    os.replace(tmp_path, out_path)
    return len(data)


def _build_backends(work_dir: Path) -> tuple[Any, Any, Any]:
    from comix_imgedit.testing.fakes import FakeCodec, FakeEngine, FakeProjectStore

    _ = work_dir
    engine_cls = _try_load_attr("comix_imgedit.core", "Engine") or FakeEngine
    codec_cls = _try_load_attr("comix_imgedit.io", "Codec") or FakeCodec
    store_cls = _try_load_attr("comix_imgedit.io", "ProjectStore") or FakeProjectStore
    return engine_cls(), codec_cls(), store_cls()


def _create_edited_cheek_patch(demo_arr: Any, rect: Any) -> Any:
    """Create a crisp modified patch (cooler cyan/gold cheek highlight edit) for diff heatmap."""
    import numpy as np
    from PIL import Image, ImageDraw

    patch = demo_arr[rect.y : rect.y2, rect.x : rect.x2].copy()
    pil_patch = Image.fromarray(patch, mode="RGBA")
    draw = ImageDraw.Draw(pil_patch, "RGBA")
    w, h = rect.w, rect.h
    draw.ellipse(
        (w // 5, h // 4, w - w // 5, h - h // 4),
        fill=(72, 214, 236, 255),
        outline=(24, 26, 34, 255),
        width=2,
    )
    draw.ellipse(
        (w // 3, h // 3, w // 2 + 6, h // 2 + 4),
        fill=(255, 248, 196, 255),
    )
    return np.ascontiguousarray(np.asarray(pil_patch, dtype=np.uint8))


def _activate_heatmap_mode(dialog: Any) -> None:
    """Switch ReplaceReviewDialog into Diff heatmap mode across common method/button APIs."""
    from PySide6.QtWidgets import QAbstractButton, QComboBox

    for method_name in ("set_view_mode", "set_mode", "select_mode", "show_diff_heatmap"):
        fn = getattr(dialog, method_name, None)
        if callable(fn):
            try:
                sig = inspect.signature(fn)
                if len(sig.parameters) == 0:
                    fn()
                    return
                for mode_arg in ("diff", "heatmap", "diff_heatmap", "Diff heatmap", 2):
                    try:
                        fn(mode_arg)
                        return
                    except (ValueError, TypeError, KeyError):
                        continue
            except Exception:
                pass

    for btn in dialog.findChildren(QAbstractButton):
        label = btn.text().lower()
        if "diff" in label or "heatmap" in label:
            btn.click()
            return

    for combo in dialog.findChildren(QComboBox):
        for i in range(combo.count()):
            txt = combo.itemText(i).lower()
            if "diff" in txt or "heatmap" in txt:
                combo.setCurrentIndex(i)
                return


def _make_MainWindow(
    main_window_cls: Any,
    doc_cls: Any,
    engine: Any,
    codec: Any,
    store: Any,
    project_dir: Path,
) -> Any:
    mw_sig = inspect.signature(main_window_cls)
    mw_kwargs: dict[str, Any] = {}
    if "controller" in mw_sig.parameters and doc_cls is not None:
        ctrl_sig = inspect.signature(doc_cls)
        c_kwargs: dict[str, Any] = {}
        for k, v in [
            ("engine", engine),
            ("codec", codec),
            ("store", store),
            ("project_dir", project_dir),
        ]:
            if k in ctrl_sig.parameters:
                c_kwargs[k] = v
        mw_kwargs["controller"] = doc_cls(**c_kwargs)
    elif "document" in mw_sig.parameters and doc_cls is not None:
        ctrl_sig = inspect.signature(doc_cls)
        c_kwargs = {
            k: v
            for k, v in [
                ("engine", engine),
                ("codec", codec),
                ("store", store),
                ("project_dir", project_dir),
            ]
            if k in ctrl_sig.parameters
        }
        mw_kwargs["document"] = doc_cls(**c_kwargs)
    else:
        for k, v in [("engine", engine), ("codec", codec), ("store", store)]:
            if k in mw_sig.parameters:
                mw_kwargs[k] = v
    return main_window_cls(**mw_kwargs)


def _build_synthetic_mask_and_bbox(
    kind_name: str,
    canvas_w: int,
    canvas_h: int,
) -> tuple[Any, Any, dict[str, Any]]:
    """Build full_mask, tight bbox, and cropped mask using core.rasterizer (or NumPy fallback)."""
    import numpy as np

    from comix_imgedit.contracts import COVERAGE_RULE, RectI

    _ = COVERAGE_RULE
    rasterize_ellipse = _try_load_attr("comix_imgedit.core.rasterizer", "rasterize_ellipse")
    rasterize_polygon = _try_load_attr("comix_imgedit.core.rasterizer", "rasterize_polygon")
    rasterize_path = _try_load_attr("comix_imgedit.core.rasterizer", "rasterize_path")
    tight_bbox_from_mask = _try_load_attr("comix_imgedit.core.rasterizer", "tight_bbox_from_mask")

    if kind_name == "ellipse":
        cx, cy, rx, ry = 1026.0, 190.0, 92.0, 88.0
        geom = {"type": "ellipse", "cx": cx, "cy": cy, "rx": rx, "ry": ry}
        if rasterize_ellipse is not None:
            full_m = rasterize_ellipse(cx, cy, rx, ry, canvas_w, canvas_h)
        else:
            ys, xs = np.ogrid[:canvas_h, :canvas_w]
            inside = (((xs + 0.5 - cx) / rx) ** 2 + ((ys + 0.5 - cy) / ry) ** 2) < 1.0
            full_m = np.where(inside, 255, 0).astype(np.uint8)
    elif kind_name == "polygon":
        pts = [(828.0, 424.0), (1216.0, 416.0), (1222.0, 676.0), (826.0, 676.0)]
        geom = {"type": "polygon", "points": [[x, y] for x, y in pts]}
        if rasterize_polygon is not None:
            full_m = rasterize_polygon([pts], canvas_w, canvas_h)
        else:
            full_m = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
            full_m[416:676, 826:1222] = 255
    else:  # bezier
        cmds: list[list[Any]] = [
            ["M", 412.0, 344.0],
            ["C", 422.0, 322.0, 468.0, 322.0, 478.0, 346.0],
            ["C", 484.0, 368.0, 458.0, 382.0, 434.0, 378.0],
            ["C", 416.0, 374.0, 406.0, 358.0, 412.0, 344.0],
            ["Z"],
        ]
        geom = {"type": "bezier", "commands": cmds}
        if rasterize_path is not None:
            full_m = rasterize_path(cmds, canvas_w, canvas_h)
        else:
            ys, xs = np.ogrid[:canvas_h, :canvas_w]
            inside = (((xs - 445.0) / 34.0) ** 2 + ((ys - 352.0) / 24.0) ** 2) < 1.0
            full_m = np.where(inside, 255, 0).astype(np.uint8)

    if tight_bbox_from_mask is not None:
        bbox, cropped = tight_bbox_from_mask(full_m)
    else:
        nz_y, nz_x = np.nonzero(full_m > 0)
        x0, x1 = int(nz_x.min()), int(nz_x.max()) + 1
        y0, y1 = int(nz_y.min()), int(nz_y.max()) + 1
        bbox = RectI(x0, y0, x1 - x0, y1 - y0)
        cropped = full_m[y0:y1, x0:x1].copy()
    return full_m, (bbox, cropped), geom


def _capture_batch_segments_screenshot(
    app: Any,
    main_window_cls: Any,
    doc_cls: Any,
    engine: Any,
    codec: Any,
    store: Any,
    demo_arr: Any,
    demo_path: Path,
    work_dir: Path,
    out_dir: Path,
) -> Path | None:
    """Capture `docs/screenshots/batch_segments.png` showing mixed vector/rect segments
    with varied status chips (`Draft`, `Exported`, `Replaced`, `Missing`).
    """
    from comix_imgedit.contracts import (
        COVERAGE_RULE,
        MaskSpec,
        RectI,
        SegmentKind,
        SegmentRecord,
        SegmentState,
    )
    from scripts.make_fixtures import write_rgba8_png_pypng

    proj_dir = work_dir / "batch_segments_proj"
    proj_dir.mkdir(parents=True, exist_ok=True)
    win = _make_MainWindow(main_window_cls, doc_cls, engine, codec, store, proj_dir)
    win.resize(1380, 840)
    win.show()
    app.processEvents()

    if hasattr(win, "open_image_path"):
        win.open_image_path(demo_path, project_dir=proj_dir)
    elif hasattr(win, "controller") and hasattr(win.controller, "open_image"):
        win.controller.open_image(demo_path, project_dir=proj_dir)
    app.processEvents()

    ctrl = getattr(win, "controller", None) or getattr(win, "document", None)
    if ctrl is None or ctrl.manifest is None:
        win.close()
        return None

    cw, ch = ctrl.manifest.canvas.width, ctrl.manifest.canvas.height

    def _add_vector_or_record(
        kind: SegmentKind,
        name: str,
        full_mask: Any,
        bbox: RectI,
        cropped_mask: Any,
        geom: dict[str, Any],
    ) -> SegmentRecord:
        if hasattr(ctrl, "add_vector_segment"):
            return ctrl.add_vector_segment(kind, geom, full_mask, name=name)
        sid = ctrl.manifest.allocate_segment_id()
        next_z = max((s.z for s in ctrl.manifest.segments), default=0) + 1
        seg = SegmentRecord(
            id=sid,
            name=name,
            kind=kind,
            state=SegmentState.DRAFT,
            z=next_z,
            bbox=bbox,
            export_rect=bbox,
            geometry=geom,
            mask=MaskSpec(
                encoding="png_gray8_binary",
                path=f"masks/{sid}.mask.png",
                coverage_rule=COVERAGE_RULE,
                area_px=int((cropped_mask > 0).sum()),
                raster_sha256=engine.mask_sha256(cropped_mask),
            ),
        )
        ctrl.masks[sid] = cropped_mask
        ctrl.manifest.segments.append(seg)
        ctrl.persist_manifest()
        return seg

    # 1. Rect segment (Speech balloon) -> EXPORTED
    rect_balloon = RectI(72, 72, 236, 148)
    s_rect = ctrl.add_rect_segment(rect_balloon, name="Speech")
    ctrl.export_segment(s_rect.id, out_path=work_dir / "s0001_balloon.png")

    # 2. Bézier segment (Cheek highlight) -> REPLACED with cyan/gold edit
    full_bz, (bb_bz, crop_bz), geom_bz = _build_synthetic_mask_and_bbox("bezier", cw, ch)
    s_bezier = _add_vector_or_record(
        SegmentKind.BEZIER, "Cheek", full_bz, bb_bz, crop_bz, geom_bz
    )
    edited_bz = _create_edited_cheek_patch(demo_arr, s_bezier.export_rect)
    edited_bz_path = work_dir / "s0002_bezier_edit.png"
    write_rgba8_png_pypng(edited_bz, edited_bz_path)
    cand_bz, _ = ctrl.prepare_replace(s_bezier.id, edited_bz_path)
    ctrl.apply_replace(s_bezier.id, cand_bz, source_name=edited_bz_path.name)

    # 3. Ellipse segment (Sunburst emblem) -> MISSING
    full_el, (bb_el, crop_el), geom_el = _build_synthetic_mask_and_bbox("ellipse", cw, ch)
    s_ellipse = _add_vector_or_record(
        SegmentKind.ELLIPSE, "Emblem", full_el, bb_el, crop_el, geom_el
    )
    if hasattr(ctrl, "set_segment_state"):
        ctrl.set_segment_state(s_ellipse.id, SegmentState.MISSING)
    else:
        s_ellipse.state = SegmentState.MISSING

    # 4. Polygon segment (Skyline Panel) -> DRAFT
    full_pg, (bb_pg, crop_pg), geom_pg = _build_synthetic_mask_and_bbox("polygon", cw, ch)
    s_poly = _add_vector_or_record(
        SegmentKind.POLYGON, "Skyline", full_pg, bb_pg, crop_pg, geom_pg
    )
    _ = s_poly

    if hasattr(win, "select_segment"):
        win.select_segment(s_bezier.id)
    if hasattr(win, "viewport") and ctrl.composite_raster is not None:
        win.viewport.set_raster(ctrl.composite_raster, fit=True)
    if hasattr(win, "refresh"):
        win.refresh()
    app.processEvents()

    batch_shot = out_dir / "batch_segments.png"
    sz = _save_optimized_png_under_budget(win.grab(), batch_shot)
    assert sz <= MAX_SCREENSHOT_BYTES, f"batch_segments.png exceeded 300 KB ({sz} B)"
    win.close()
    app.processEvents()
    return batch_shot


def _capture_reconstruction_coverage_screenshot(
    app: Any,
    demo_arr: Any,
    out_dir: Path,
) -> Path | None:
    """Capture `docs/screenshots/reconstruction_coverage.png` using `ReconstructionDialog`
    (from `comix_imgedit.ui.dialogs`) with an incomplete coverage report showing the green/red
    coverage preview thumbnail.
    """
    import numpy as np

    from comix_imgedit.contracts import CoverageReport

    recon_cls = _try_load_attr("comix_imgedit.ui.dialogs", "ReconstructionDialog")
    if recon_cls is None:
        print(
            "[make_screenshots] comix_imgedit.ui.dialogs.ReconstructionDialog not present yet; "
            "skipping reconstruction_coverage.png cleanly."
        )
        return None

    h, w = demo_arr.shape[:2]
    cov_mask = np.full((h, w), 255, dtype=np.uint8)
    # Mark two crisp missing regions (a curved emblem hole in panel 2 and a speech block hole)
    ys, xs = np.ogrid[:h, :w]
    emblem_hole = ((xs - 1026) ** 2 + (ys - 190) ** 2) <= 96**2
    panel_hole = (xs >= 826) & (xs < 1090) & (ys >= 438) & (ys < 660)
    cov_mask[emblem_hole] = 0
    cov_mask[panel_hole] = 0

    emblem_missing = int(np.count_nonzero(emblem_hole))
    panel_missing = int(np.count_nonzero(panel_hole & ~emblem_hole))
    missing_px = int(np.count_nonzero(cov_mask == 0))
    total_px = w * h
    covered_px = total_px - missing_px

    partial_canvas = demo_arr.copy()
    partial_canvas[cov_mask == 0] = 0

    report = CoverageReport(
        canvas_width=w,
        canvas_height=h,
        total_pixels=total_px,
        covered_pixels=covered_px,
        missing_pixels=missing_px,
        missing_segment_ids=("s0003", "s0005"),
        missing_counts_by_id={"s0003": emblem_missing, "s0005": panel_missing},
        coverage_mask=cov_mask,
    )

    sig = inspect.signature(recon_cls)
    candidate_kwargs: dict[str, Any] = {
        "report": report,
        "coverage_report": report,
        "rebuilt_raster": partial_canvas,
        "canvas_raster": partial_canvas,
        "raster": partial_canvas,
        "parent": None,
    }
    kwargs: dict[str, Any] = {}
    positional: list[Any] = []
    for pname, param in sig.parameters.items():
        if pname in candidate_kwargs:
            if param.kind == inspect.Parameter.POSITIONAL_ONLY:
                positional.append(candidate_kwargs[pname])
            else:
                kwargs[pname] = candidate_kwargs[pname]
        elif (
            param.default is inspect.Parameter.empty
            and param.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            and not positional
            and "report" not in kwargs
        ):
            positional.append(report)

    try:
        dlg = recon_cls(*positional, **kwargs)
    except TypeError:
        dlg = recon_cls(report)

    from comix_imgedit.ui.main_window import DARK_STYLESHEET

    if not dlg.styleSheet():
        dlg.setStyleSheet(DARK_STYLESHEET)
    if hasattr(dlg, "canvas_size_label") and not dlg.canvas_size_label.styleSheet():
        dlg.canvas_size_label.setStyleSheet("color: #e5e7eb; font-weight: 600;")
    dlg.resize(780, 520)
    dlg.show()
    app.processEvents()

    recon_shot = out_dir / "reconstruction_coverage.png"
    sz = _save_optimized_png_under_budget(dlg.grab(), recon_shot)
    assert sz <= MAX_SCREENSHOT_BYTES, f"reconstruction_coverage.png exceeded 300 KB ({sz} B)"
    dlg.close()
    app.processEvents()
    return recon_shot


def generate_screenshots(out_dir: Path) -> list[Path]:
    """Render Phase 1 & Phase 2 UI screenshots if ui.main_window is present."""
    try:
        mw_spec = importlib.util.find_spec("comix_imgedit.ui.main_window")
    except (ModuleNotFoundError, ValueError):
        mw_spec = None

    if mw_spec is None:
        print(
            "[make_screenshots] comix_imgedit.ui.main_window is not present yet; "
            "skipping screenshot generation cleanly."
        )
        return []

    try:
        mw_mod = importlib.import_module("comix_imgedit.ui.main_window")
    except Exception as exc:
        print(
            f"[make_screenshots] comix_imgedit.ui.main_window could not be imported yet "
            f"({type(exc).__name__}: {exc}); exiting gracefully."
        )
        return []

    main_window_cls = getattr(mw_mod, "MainWindow", None)
    if main_window_cls is None:
        print("[make_screenshots] MainWindow class not found in ui.main_window; exiting cleanly.")
        return []

    from PySide6.QtWidgets import QApplication

    from comix_imgedit.contracts import RectI
    from scripts.make_fixtures import make_demo_comic_1280x720, write_rgba8_png_pypng

    app = QApplication.instance() or QApplication(sys.argv[:1])

    with tempfile.TemporaryDirectory(prefix="comix_screenshots_") as tmp_str:
        work_dir = Path(tmp_str)
        demo_arr = make_demo_comic_1280x720()
        demo_path = work_dir / "demo_comic_1280x720.png"
        write_rgba8_png_pypng(demo_arr, demo_path)

        engine, codec, store = _build_backends(work_dir)
        project_dir = work_dir / "demo_project"
        project_dir.mkdir(parents=True, exist_ok=True)
        doc_cls = _try_load_attr("comix_imgedit.app.document", "DocumentController")

        win = _make_MainWindow(main_window_cls, doc_cls, engine, codec, store, project_dir)
        win.resize(1360, 840)
        win.show()
        app.processEvents()

        # Open demo comic illustration
        if hasattr(win, "open_image_path"):
            win.open_image_path(demo_path)
        elif hasattr(win, "load_image"):
            win.load_image(demo_path)
        elif hasattr(win, "controller") and hasattr(win.controller, "open_image"):
            win.controller.open_image(demo_path)
        app.processEvents()

        # Create selection around portrait cheek highlight: RectI(408, 316, 84, 68)
        target_rect = RectI(408, 316, 84, 68)
        ctrl = getattr(win, "controller", None) or getattr(win, "document", None)
        seg_id: str | None = None

        if hasattr(win, "_on_rect_drawn"):
            win._on_rect_drawn(target_rect)
        elif hasattr(win, "viewport") and hasattr(win.viewport, "rect_drawn"):
            win.viewport.rect_drawn.emit(target_rect)
        elif ctrl is not None and hasattr(ctrl, "add_rect_segment"):
            res = ctrl.add_rect_segment(target_rect, name="cheek_highlight")
            seg_id = res.id if hasattr(res, "id") else str(res)
        app.processEvents()

        if ctrl is not None and hasattr(ctrl, "manifest") and ctrl.manifest is not None:
            if ctrl.manifest.segments:
                seg_id = ctrl.manifest.segments[-1].id

        # Export piece so Replace review can be shown on it
        exported_piece = work_dir / "s0001_exported.png"
        if seg_id is not None and ctrl is not None and hasattr(ctrl, "export_segment"):
            try:
                exp_sig = inspect.signature(ctrl.export_segment)
                if "out_path" in exp_sig.parameters:
                    ctrl.export_segment(seg_id, out_path=exported_piece)
                else:
                    ctrl.export_segment(seg_id, exported_piece)
            except Exception:
                pass
        if hasattr(win, "_refresh_ui"):
            win._refresh_ui()
        elif hasattr(win, "refresh"):
            win.refresh()
        app.processEvents()

        # Capture Screenshot 1: Main Window with selection + inspector
        main_shot = out_dir / "main_window.png"
        sz1 = _save_optimized_png_under_budget(win.grab(), main_shot)
        assert sz1 <= MAX_SCREENSHOT_BYTES, f"main_window.png exceeded 300 KB ({sz1} B)"
        written = [main_shot]

        # Capture Screenshot 2: Replace review modal with diff heatmap
        edited_patch = _create_edited_cheek_patch(demo_arr, target_rect)
        edited_path = work_dir / "cheek_edited.png"
        write_rgba8_png_pypng(edited_patch, edited_path)

        rr_cls = _try_load_attr("comix_imgedit.ui.replace_review", "ReplaceReviewDialog")
        dialog = None

        if hasattr(win, "build_replace_dialog"):
            dialog = win.build_replace_dialog(edited_path)
        elif rr_cls is not None and ctrl is not None and seg_id is not None:
            replacement_raster, stats = ctrl.prepare_replace(seg_id, edited_path)
            seg = ctrl.manifest.get_segment(seg_id)
            orig_patch = engine.extract_patch(demo_arr, target_rect)
            rr_sig = inspect.signature(rr_cls)
            rr_kwargs: dict[str, Any] = {}
            candidate_args = {
                "base_raster": demo_arr,
                "canvas_raster": getattr(ctrl, "composite_raster", demo_arr),
                "composite_raster": getattr(ctrl, "composite_raster", demo_arr),
                "canvas": getattr(ctrl, "composite_raster", demo_arr),
                "segment": seg,
                "export_rect": target_rect,
                "rect": target_rect,
                "original_patch": orig_patch,
                "original": orig_patch,
                "replacement_patch": replacement_raster.data,
                "replacement": replacement_raster.data,
                "replacement_raster": replacement_raster,
                "stats": stats,
                "preview_stats": stats,
                "parent": win,
            }
            for param_name in rr_sig.parameters:
                if param_name in candidate_args:
                    rr_kwargs[param_name] = candidate_args[param_name]
            try:
                dialog = rr_cls(**rr_kwargs)
            except TypeError:
                dialog = None

        if dialog is not None:
            dialog.resize(1040, 720)
            dialog.show()
            app.processEvents()
            _activate_heatmap_mode(dialog)
            app.processEvents()

            review_shot = out_dir / "replace_review.png"
            sz2 = _save_optimized_png_under_budget(dialog.grab(), review_shot)
            assert sz2 <= MAX_SCREENSHOT_BYTES, f"replace_review.png exceeded 300 KB ({sz2} B)"
            written.append(review_shot)
            dialog.close()

        win.close()
        app.processEvents()

        # Capture Screenshot 3: Multi-segment mixed kinds & status chips (`batch_segments.png`)
        batch_shot = _capture_batch_segments_screenshot(
            app,
            main_window_cls,
            doc_cls,
            engine,
            codec,
            store,
            demo_arr,
            demo_path,
            work_dir,
            out_dir,
        )
        if batch_shot is not None:
            written.append(batch_shot)

        # Capture Screenshot 4: ReconstructionDialog coverage report (`reconstruction_coverage.png`)
        recon_shot = _capture_reconstruction_coverage_screenshot(app, demo_arr, out_dir)
        if recon_shot is not None:
            written.append(recon_shot)

        # Capture Screenshot 5: Seeded jigsaw partition (`jigsaw_partition.png`)
        jig_win = _make_MainWindow(main_window_cls, doc_cls, engine, codec, store, project_dir)
        jig_win.resize(1360, 840)
        jig_win.show()
        app.processEvents()
        if hasattr(jig_win, "open_image_path"):
            jig_win.open_image_path(demo_path)
            app.processEvents()
        if hasattr(jig_win, "apply_generator_params"):
            jig_win.apply_generator_params(
                "jigsaw_grid", rows=3, cols=4, seed=20261220, tab_ratio=0.22
            )
            app.processEvents()
            jig_shot = out_dir / "jigsaw_partition.png"
            sz5 = _save_optimized_png_under_budget(jig_win.grab(), jig_shot)
            assert sz5 <= MAX_SCREENSHOT_BYTES, f"jigsaw_partition.png exceeded 300 KB ({sz5} B)"
            written.append(jig_shot)
        jig_win.close()
        app.processEvents()

    for p in written:
        print(f"[make_screenshots] wrote {p} ({p.stat().st_size} bytes)")
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render reproducible offscreen UI screenshots using demo_comic_1280x720.png."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "docs" / "screenshots",
        help="Output directory for optimized PNG screenshots (default: docs/screenshots).",
    )
    args = parser.parse_args(argv)
    generate_screenshots(args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
