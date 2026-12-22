"""Reproducible offscreen screenshot generator for Comix Fix / Comix ImgEdit.

Showcases realistic segment round-trip editing (rectangles, squares, and curved
feature patches) on ``test-image/image_6139b41b.png`` (falling back to a synthetic
portrait if the local fixture is absent). All PNGs are optimized to <= 300 KB.
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform == "win32" and Path(r"C:\Windows\Fonts").is_dir():
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

MAX_SCREENSHOT_BYTES = 300 * 1024


def _save_optimized_png_under_budget(qpixmap: Any, out_path: Path) -> int:
    from PIL import Image
    from PySide6.QtCore import QBuffer, QIODevice

    out_path.parent.mkdir(parents=True, exist_ok=True)
    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    qpixmap.save(buf, "PNG")
    raw_bytes = bytes(buf.data())
    buf.close()

    with Image.open(io.BytesIO(raw_bytes)) as pil_img:
        rgba = pil_img.convert("RGBA")
        bio = io.BytesIO()
        rgba.save(bio, format="PNG", optimize=True, compress_level=9)
        data = bio.getvalue()
        if len(data) > MAX_SCREENSHOT_BYTES:
            quant = rgba.convert("RGB").quantize(colors=256, method=Image.Quantize.FASTOCTREE)
            bio2 = io.BytesIO()
            quant.save(bio2, format="PNG", optimize=True, compress_level=9)
            data = bio2.getvalue()
        if len(data) > MAX_SCREENSHOT_BYTES:
            scaled = rgba.resize(
                (int(rgba.width * 0.85), int(rgba.height * 0.85)),
                Image.Resampling.LANCZOS,
            )
            quant2 = scaled.convert("RGB").quantize(colors=256, method=Image.Quantize.FASTOCTREE)
            bio3 = io.BytesIO()
            quant2.save(bio3, format="PNG", optimize=True, compress_level=9)
            data = bio3.getvalue()

    tmp = out_path.with_suffix(".tmp.png")
    tmp.write_bytes(data)
    os.replace(tmp, out_path)
    return len(data)


def _resolve_demo_image(work_dir: Path) -> Path:
    portrait = REPO_ROOT / "test-image" / "image_6139b41b.png"
    if portrait.is_file():
        return portrait
    from scripts.make_fixtures import make_demo_comic_1280x720, write_rgba8_png_pypng

    fallback = work_dir / "demo_comic_1280x720.png"
    write_rgba8_png_pypng(make_demo_comic_1280x720(), fallback)
    return fallback


def _warm_relight_patch(patch: np.ndarray) -> np.ndarray:
    """Apply a realistic subtle warm highlight / contrast lift inside the patch."""
    out = patch.astype(np.float32)
    h, w = out.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - w * 0.5) / max(1.0, w * 0.45)
    ny = (yy - h * 0.5) / max(1.0, h * 0.45)
    falloff = np.clip(1.0 - (nx * nx + ny * ny), 0.0, 1.0)
    out[..., 0] = np.clip(out[..., 0] + 26.0 * falloff, 0.0, 255.0)
    out[..., 1] = np.clip(out[..., 1] + 14.0 * falloff, 0.0, 255.0)
    out[..., 2] = np.clip(out[..., 2] + 4.0 * falloff, 0.0, 255.0)
    return np.ascontiguousarray(np.round(out).astype(np.uint8))


def generate_screenshots(out_dir: Path) -> list[Path]:
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    from comix_imgedit.contracts import (
        PNG_TEXT_KEY,
        CoverageReport,
        RectI,
        SegmentKind,
        SegmentState,
    )
    from comix_imgedit.core import Engine, rasterize_ellipse
    from comix_imgedit.io import Codec, ProjectStore
    from comix_imgedit.ui.dialogs import ReconstructionDialog
    from comix_imgedit.ui.main_window import DARK_STYLESHEET, MainWindow

    app = QApplication.instance() or QApplication(sys.argv[:1])
    icon_file = REPO_ROOT / "assets" / "comix-fix.ico"
    if icon_file.is_file():
        app.setWindowIcon(QIcon(str(icon_file)))

    engine = Engine()
    codec = Codec()
    store = ProjectStore()
    written: list[Path] = []

    with tempfile.TemporaryDirectory(prefix="comix_shots_") as tmp_str:
        work_dir = Path(tmp_str)
        src_img = _resolve_demo_image(work_dir)
        base_arr = codec.decode_image(src_img).data
        h, w = base_arr.shape[:2]
        is_portrait = (w, h) == (928, 1152)

        # Realistic segment coordinates tailored to image_6139b41b.png (928x1152)
        eyes_rect = RectI(360, 320, 340, 155) if is_portrait else RectI(340, 240, 220, 110)
        cheek_ellipse = (490.0, 555.0, 74.0, 62.0) if is_portrait else (450.0, 350.0, 44.0, 34.0)
        lips_rect = RectI(500, 575, 170, 110) if is_portrait else RectI(380, 390, 110, 64)
        hair_sq = RectI(165, 155, 220, 220) if is_portrait else RectI(180, 140, 160, 160)
        collar_rect = RectI(375, 920, 220, 165) if is_portrait else RectI(310, 510, 220, 130)

        # ------------------------------------------------------------------
        # 1. Main window with realistic rectangular selection & inspector
        # ------------------------------------------------------------------
        win = MainWindow(engine=engine, codec=codec, store=store)
        win.resize(1360, 840)
        win.show()
        win.open_image_path(src_img)
        seg_eyes = win.controller.add_rect_segment(eyes_rect, name="Eyes")
        win.controller.export_segment(seg_eyes.id)
        win.select_segment(seg_eyes.id)
        win._sync_segments_ui()
        win._refresh_action_states()
        app.processEvents()

        shot1 = out_dir / "main_window.png"
        sz1 = _save_optimized_png_under_budget(win.grab(), shot1)
        assert sz1 <= MAX_SCREENSHOT_BYTES, f"main_window.png > 300 KB ({sz1})"
        written.append(shot1)

        # ------------------------------------------------------------------
        # 2. Replace review modal (edited Eyes rectangle with diff heatmap)
        # ------------------------------------------------------------------
        orig_eyes = engine.extract_patch(base_arr, eyes_rect)
        edited_eyes = _warm_relight_patch(orig_eyes)
        edited_png = work_dir / f"{seg_eyes.id}.png"
        assert win.controller.manifest is not None
        codec.save_png(
            edited_eyes,
            edited_png,
            text_metadata={PNG_TEXT_KEY: f"{win.controller.manifest.project_id}/{seg_eyes.id}"},
        )
        dlg = win.build_replace_dialog(edited_png, seg_id=seg_eyes.id)
        assert dlg is not None
        dlg.resize(1040, 720)
        dlg.show()
        dlg.set_view_mode("diff")
        app.processEvents()

        shot2 = out_dir / "replace_review.png"
        sz2 = _save_optimized_png_under_budget(dlg.grab(), shot2)
        assert sz2 <= MAX_SCREENSHOT_BYTES, f"replace_review.png > 300 KB ({sz2})"
        written.append(shot2)
        dlg.close()
        win.close()
        app.processEvents()

        # ------------------------------------------------------------------
        # 3. Multi-segment portrait retouching (rectangles, squares, ellipse)
        # ------------------------------------------------------------------
        bwin = MainWindow(engine=engine, codec=codec, store=store)
        bwin.resize(1360, 840)
        bwin.show()
        bwin.open_image_path(src_img)

        s1 = bwin.controller.add_rect_segment(eyes_rect, name="Eyes")
        bwin.controller.export_segment(s1.id)

        cx, cy, rx, ry = cheek_ellipse
        cheek_mask = rasterize_ellipse(cx, cy, rx, ry, w, h)
        s2 = bwin.controller.add_vector_segment(
            SegmentKind.ELLIPSE,
            {"type": "ellipse", "cx": cx, "cy": cy, "rx": rx, "ry": ry},
            cheek_mask,
            name="Cheek light",
        )
        bwin.controller.export_segment(s2.id)
        cheek_orig = bwin.controller.extract_segment_current_patch(s2.id)
        cheek_edit = _warm_relight_patch(cheek_orig)
        cheek_png = work_dir / f"{s2.id}.png"
        assert bwin.controller.manifest is not None
        codec.save_png(
            cheek_edit,
            cheek_png,
            text_metadata={PNG_TEXT_KEY: f"{bwin.controller.manifest.project_id}/{s2.id}"},
        )
        repl_cheek, _ = bwin.controller.prepare_replace(s2.id, cheek_png)
        bwin.controller.apply_replace(s2.id, repl_cheek, cheek_png.name)

        bwin.controller.add_rect_segment(lips_rect, name="Lips")
        s4 = bwin.controller.add_rect_segment(hair_sq, name="Hair square")
        bwin.controller.export_segment(s4.id)
        s5 = bwin.controller.add_rect_segment(collar_rect, name="Collar")
        bwin.controller.export_segment(s5.id)
        bwin.controller.set_segment_state(s5.id, SegmentState.MISSING)

        bwin.select_segment(s2.id)
        if bwin.controller.composite_raster is not None:
            bwin.viewport.set_raster(bwin.controller.composite_raster, fit=True)
        bwin._sync_segments_ui()
        bwin._refresh_action_states()
        app.processEvents()

        shot3 = out_dir / "batch_segments.png"
        sz3 = _save_optimized_png_under_budget(bwin.grab(), shot3)
        assert sz3 <= MAX_SCREENSHOT_BYTES, f"batch_segments.png > 300 KB ({sz3})"
        written.append(shot3)
        bwin.close()
        app.processEvents()

        # ------------------------------------------------------------------
        # 4. Reconstruction coverage report dialog
        # ------------------------------------------------------------------
        cov_mask = np.full((h, w), 255, dtype=np.uint8)
        cov_mask[eyes_rect.y : eyes_rect.y2, eyes_rect.x : eyes_rect.x2] = 0
        cov_mask[collar_rect.y : collar_rect.y2, collar_rect.x : collar_rect.x2] = 0
        missing_px = int(np.count_nonzero(cov_mask == 0))
        total_px = w * h
        report = CoverageReport(
            canvas_width=w,
            canvas_height=h,
            total_pixels=total_px,
            covered_pixels=total_px - missing_px,
            missing_pixels=missing_px,
            missing_segment_ids=(s1.id, s5.id),
            missing_counts_by_id={s1.id: eyes_rect.area, s5.id: collar_rect.area},
            coverage_mask=cov_mask,
        )
        rdlg = ReconstructionDialog(report)
        if not rdlg.styleSheet():
            rdlg.setStyleSheet(DARK_STYLESHEET)
        rdlg.resize(780, 520)
        rdlg.show()
        app.processEvents()

        shot4 = out_dir / "reconstruction_coverage.png"
        sz4 = _save_optimized_png_under_budget(rdlg.grab(), shot4)
        assert sz4 <= MAX_SCREENSHOT_BYTES, f"reconstruction_coverage.png > 300 KB ({sz4})"
        written.append(shot4)
        rdlg.close()
        app.processEvents()

        # ------------------------------------------------------------------
        # 5. Foreground Protection / Fog Masking mode
        # ------------------------------------------------------------------
        fwin = MainWindow(engine=engine, codec=codec, store=store)
        fwin.resize(1360, 840)
        fwin.show()
        fwin.open_image_path(src_img)
        fwin.set_workspace_mode("fog")
        if is_portrait:
            # Protect the character portrait subject with cloud stamps + ellipse
            fwin.apply_fog_shape("ellipse", {"cx": 480.0, "cy": 470.0, "rx": 225.0, "ry": 265.0})
            fwin.apply_fog_shape("cloud", {"cx": 465.0, "cy": 870.0, "radius": 245.0})
            fwin.apply_fog_shape("cloud", {"cx": 270.0, "cy": 580.0, "radius": 135.0})
            # Show live on-canvas Brush ring + floating Paintbrush icon badge
            fwin.viewport._hover_view = fwin.viewport.canonical_to_view(640.0, 610.0)
            fwin.viewport._has_hover = True
            fwin.viewport.set_fog_brush_radius(48.0)
            fwin.fog_panel.brush_size_spin.setValue(48)
        else:
            fwin.apply_fog_shape("ellipse", {"cx": 480.0, "cy": 350.0, "rx": 180.0, "ry": 210.0})
            fwin.apply_fog_shape("cloud", {"cx": 480.0, "cy": 540.0, "radius": 150.0})
            fwin.viewport._hover_view = fwin.viewport.canonical_to_view(620.0, 420.0)
            fwin.viewport._has_hover = True
        app.processEvents()

        shot5 = out_dir / "fog_mask.png"
        sz5 = _save_optimized_png_under_budget(fwin.grab(), shot5)
        assert sz5 <= MAX_SCREENSHOT_BYTES, f"fog_mask.png > 300 KB ({sz5})"
        written.append(shot5)
        fwin.close()
        app.processEvents()

        # ------------------------------------------------------------------
        # 6. Segment Resizer tab matched to curved cheek segment
        # ------------------------------------------------------------------
        rwin = MainWindow(engine=engine, codec=codec, store=store)
        rwin.resize(1360, 840)
        rwin.show()
        rwin.open_image_path(src_img)
        rwin.controller.add_rect_segment(eyes_rect, name="Eyes")
        cx, cy, rx, ry = cheek_ellipse
        cmask = rasterize_ellipse(cx, cy, rx, ry, w, h)
        s_cheek = rwin.controller.add_vector_segment(
            SegmentKind.ELLIPSE,
            {"type": "ellipse", "cx": cx, "cy": cy, "rx": rx, "ry": ry},
            cmask,
            name="Cheek light",
        )
        rwin.select_segment(s_cheek.id)
        rwin.set_workspace_mode("resizer")
        # Import the portrait itself as a demo external image being fitted/cropped to Cheek light
        rwin.import_resizer_image(src_img)
        rwin.segment_resizer.view_compare_btn.click()
        app.processEvents()

        shot6 = out_dir / "segment_resizer.png"
        sz6 = _save_optimized_png_under_budget(rwin.grab(), shot6)
        assert sz6 <= MAX_SCREENSHOT_BYTES, f"segment_resizer.png > 300 KB ({sz6})"
        written.append(shot6)
        rwin.close()
        app.processEvents()

    for p in written:
        print(f"[make_screenshots] wrote {p} ({p.stat().st_size} bytes)")
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render reproducible offscreen UI screenshots for Comix Fix."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "docs" / "screenshots",
    )
    args = parser.parse_args(argv)
    generate_screenshots(args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
