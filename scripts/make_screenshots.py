"""Reproducible offscreen screenshot generator for Comix ImgEdit Phase 1.

Uses ``QT_QPA_PLATFORM=offscreen`` and ``demo_comic_1280x720.png`` generated via
``scripts/make_fixtures.py`` (zero copyrighted content). When ``comix_imgedit.ui.main_window``
is not yet present in an isolated worker workspace, exits gracefully with a clear message.
When present, renders:
1. ``docs/screenshots/main_window.png`` (<= 300 KB): Main window with active selection & inspector
2. ``docs/screenshots/replace_review.png`` (<= 300 KB): Replace review modal with diff heatmap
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
    # Paint a vibrant gold-cyan star/blush highlight inside the cheek patch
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

    # Search child buttons / radio buttons / tabs for "Diff" or "Heatmap"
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


def generate_screenshots(out_dir: Path) -> list[Path]:
    """Render main window and Replace review modal screenshots if ui.main_window is present."""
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

        # Instantiate MainWindow with supported dependency kwargs
        mw_sig = inspect.signature(main_window_cls)
        mw_kwargs: dict[str, Any] = {}
        doc_cls = _try_load_attr("comix_imgedit.app.document", "DocumentController")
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

        win = main_window_cls(**mw_kwargs)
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

        # Build edited cheek patch and render Replace review modal with diff heatmap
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
