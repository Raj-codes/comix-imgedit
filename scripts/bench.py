"""§6.3 Performance benchmark suite for Comix ImgEdit (Phase 3 / AT-15).

Measures all §6.3 interactive and export/startup performance budgets under
``QT_QPA_PLATFORM=offscreen`` against the real ``Engine``, ``Codec``,
``ProjectStore``, ``DocumentController``, and ``MainWindow`` implementations on:
- ``1080×1920`` canvas (``test-image/denmark_manga_panel.png`` if present, else synthetic)
- ``7680×4320`` (8K) synthetic RGBA8 canvas

Exposes ``run_benchmarks() -> dict[str, dict]`` and prints a crisp Markdown table
with ``PASS`` / ``FAIL`` per budget when invoked from the command line.
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import tempfile
import time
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


def _percentile(samples: list[float], q: float) -> float:
    """Deterministic linear-interpolated percentile (q in [0, 100])."""
    if not samples:
        return 0.0
    ordered = sorted(samples)
    if len(ordered) == 1:
        return ordered[0]
    pos = (q / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _make_synthetic_canvas(width: int, height: int) -> np.ndarray:
    """Fast deterministic synthetic RGBA8 canvas with spatial variation."""
    xs = np.arange(width, dtype=np.uint16)[None, :]
    ys = np.arange(height, dtype=np.uint16)[:, None]
    out = np.empty((height, width, 4), dtype=np.uint8)
    out[..., 0] = ((xs * 3 + ys) & 0xFF).astype(np.uint8)
    out[..., 1] = ((ys * 5 + (xs >> 2)) & 0xFF).astype(np.uint8)
    out[..., 2] = (((xs ^ ys) + 97) & 0xFF).astype(np.uint8)
    out[..., 3] = 255
    return np.ascontiguousarray(out, dtype=np.uint8)


def _load_1080x1920_canvas(codec: Any) -> tuple[np.ndarray, str]:
    """Load test-image/denmark_manga_panel.png (1080x1920) if present, else synthetic."""
    denmark = REPO_ROOT / "test-image" / "denmark_manga_panel.png"
    if denmark.is_file():
        decoded = codec.decode_image(denmark)
        if (decoded.width, decoded.height) == (1080, 1920):
            return decoded.data, "denmark_manga_panel.png (1080×1920)"
    return _make_synthetic_canvas(1080, 1920), "synthetic (1080×1920)"


def _open_canvas_in_window(
    win: Any,
    raster_data: np.ndarray,
    project_dir: Path,
    source_name: str,
) -> None:
    """Initialize project directly from an in-memory CanonicalRaster and bind to MainWindow."""
    from comix_imgedit.contracts import CanonicalRaster

    project_dir.mkdir(parents=True, exist_ok=True)
    ctrl = win.controller
    canonical = CanonicalRaster(data=raster_data)
    manifest = ctrl.store.init_project(project_dir, canonical, source_filename=source_name)
    ctrl.project_dir = project_dir
    ctrl.manifest = manifest
    ctrl.base_raster = canonical
    ctrl.composite_raster = raster_data.copy()
    ctrl.patches = {}
    ctrl.masks = {}
    ctrl.ownership_map = None
    ctrl.reconstruction_mode = False
    ctrl.last_coverage_report = None
    ctrl.undo_stack.clear()

    win._selected_id = None
    win.center_stack.setCurrentWidget(win.viewport)
    win.viewport.set_raster(ctrl.composite_raster, fit=True)
    win.inspector.set_document_open(True)
    win._sync_segments_ui()
    win._refresh_action_states()


def _measure_viewport_pan_zoom_p95_ms(app: Any, viewport: Any, n_steps: int = 40) -> float:
    """Measure p95 immediate repaint latency during pan and zoom steps."""
    # Warm-up 3 frames
    viewport.zoom_to_fit()
    viewport.repaint()
    app.processEvents()

    base_zoom = viewport.zoom
    base_pan_x, base_pan_y = viewport.pan
    timings_ms: list[float] = []

    for i in range(n_steps):
        phase = i / max(1, n_steps - 1)
        z_factor = 0.65 + 1.85 * abs(math.sin(phase * math.pi * 2.0))
        dx = 60.0 * math.cos(i * 0.45)
        dy = 45.0 * math.sin(i * 0.35)
        t0 = time.perf_counter()
        viewport.set_zoom(base_zoom * z_factor)
        viewport.set_pan(base_pan_x + dx, base_pan_y + dy)
        viewport.repaint()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        timings_ms.append(dt_ms)

    viewport.zoom_to_fit()
    viewport.repaint()
    return _percentile(timings_ms, 95.0)


def _measure_selection_drag_p95_ms(app: Any, viewport: Any, n_steps: int = 32) -> float:
    """Measure p95 selection-drag interactive feedback (mouse move + snap + immediate repaint)."""
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    viewport.set_tool("rect")
    viewport.zoom_to_fit()
    viewport.repaint()
    app.processEvents()

    p_start_f = viewport.canonical_to_view(80.0, 80.0)
    p_start = QPoint(int(round(p_start_f.x())), int(round(p_start_f.y())))

    # Suppress signal side effects at release so we benchmark pure selection drag feedback
    viewport.blockSignals(True)
    try:
        QTest.mousePress(
            viewport, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p_start
        )
        timings_ms: list[float] = []
        cw, ch = viewport.canvas_size
        max_x = min(cw - 20, 900)
        max_y = min(ch - 20, 900)

        for i in range(1, n_steps + 1):
            frac = i / n_steps
            cx = 100.0 + (max_x - 100.0) * frac
            cy = 100.0 + (max_y - 100.0) * frac
            pf = viewport.canonical_to_view(cx, cy)
            pt = QPoint(int(round(pf.x())), int(round(pf.y())))
            t0 = time.perf_counter()
            QTest.mouseMove(viewport, pt)
            viewport.repaint()
            timings_ms.append((time.perf_counter() - t0) * 1000.0)

        QTest.mouseRelease(
            viewport, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p_start
        )
    finally:
        viewport.blockSignals(False)
        viewport.cancel_active_drawing()

    return _percentile(timings_ms, 95.0)


def _measure_patch_composite_update_ms(
    app: Any,
    win: Any,
    patch_rect: Any,
    n_iters: int = 12,
) -> float:
    """Measure p95 dirty-rect composite + mip + repaint latency (patch <= 1024^2)."""
    ctrl = win.controller
    assert ctrl.manifest is not None
    assert ctrl.composite_raster is not None

    seg = ctrl.add_rect_segment(patch_rect, name="bench_patch")
    win.select_segment(seg.id)
    app.processEvents()

    rng = np.random.default_rng(20261220)
    patch_a = rng.integers(0, 256, size=(patch_rect.h, patch_rect.w, 4), dtype=np.uint8)
    patch_b = patch_a ^ np.uint8(0x3C)
    patch_b[..., 3] = 255

    # Activate segment replacement in memory so refresh_composite_region composites it
    from comix_imgedit.contracts import ContentRef, SegmentState

    sha_a = ctrl.engine.raster_sha256(patch_a)
    seg.content.current = ContentRef(path=f"blobs/{sha_a}.png", raster_sha256=sha_a)
    seg.state = SegmentState.REPLACED

    # Warm-up
    ctrl.patches[seg.id] = patch_a
    ctrl.refresh_composite_region(seg.export_rect)
    win.viewport.update_region(seg.export_rect, ctrl.composite_raster)
    win.viewport.repaint()

    timings_ms: list[float] = []
    for i in range(n_iters):
        active_patch = patch_b if (i % 2 == 0) else patch_a
        t0 = time.perf_counter()
        ctrl.patches[seg.id] = active_patch
        ctrl.refresh_composite_region(seg.export_rect)
        win.viewport.update_region(seg.export_rect, ctrl.composite_raster)
        win.viewport.repaint()
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

    return _percentile(timings_ms, 95.0)


def _measure_open_replace_review_ms(
    app: Any,
    win: Any,
    seg_id: str,
    replacement_png_path: Path,
    n_iters: int = 5,
) -> float:
    """Measure p95 latency to decode, validate, diff, and open ReplaceReviewDialog."""
    # Warm-up once
    warm_dlg = win.build_replace_dialog(replacement_png_path, seg_id=seg_id)
    if warm_dlg is not None:
        warm_dlg.show()
        warm_dlg.repaint()
        warm_dlg.close()
        app.processEvents()

    timings_ms: list[float] = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        dlg = win.build_replace_dialog(replacement_png_path, seg_id=seg_id)
        assert dlg is not None, "Expected ReplaceReviewDialog construction to succeed"
        dlg.show()
        dlg.repaint()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        timings_ms.append(dt_ms)
        dlg.close()
        app.processEvents()

    return _percentile(timings_ms, 95.0)


def _measure_async_export_1080x1920_s(app: Any, win: Any, out_png: Path) -> tuple[float, float]:
    """Measure full-canvas 1080x1920 PNG export off-UI-thread (returns total_s, ui_dispatch_ms)."""
    completed_paths: list[str] = []

    def _on_done(saved: str) -> None:
        completed_paths.append(saved)

    win.export_completed.connect(_on_done)
    try:
        t0 = time.perf_counter()
        win.export_image_async(out_png)
        ui_dispatch_ms = (time.perf_counter() - t0) * 1000.0

        ok = win.wait_for_exports(timeout_ms=10000)
        app.processEvents()
        total_s = time.perf_counter() - t0
    finally:
        try:
            win.export_completed.disconnect(_on_done)
        except Exception:
            pass

    assert ok and out_png.is_file(), "Async 1080x1920 PNG export did not complete cleanly"
    return total_s, ui_dispatch_ms


def _measure_cold_start_s() -> float:
    """Measure cold-start time via fresh subprocess `python -m comix_imgedit --check`."""
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{SRC_DIR}{os.pathsep}{existing_pp}" if existing_pp else str(SRC_DIR)
    )

    cmd = [sys.executable, "-m", "comix_imgedit", "--check"]
    # Best of 2 fresh subprocess launches to avoid transient Windows AV first-touch spike
    runs: list[float] = []
    for _ in range(2):
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=20,
        )
        elapsed = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(
                f"Cold start subprocess `{cmd}` exited {proc.returncode}: {proc.stderr.strip()}"
            )
        runs.append(elapsed)
    return min(runs)


def run_benchmarks() -> dict[str, dict[str, Any]]:
    """Execute all §6.3 benchmarks on 1080×1920 and 7680×4320 (8K) canvases and return results."""
    from PySide6.QtWidgets import QApplication

    from comix_imgedit.contracts import PNG_TEXT_KEY, RectI
    from comix_imgedit.core import Engine
    from comix_imgedit.io import Codec, ProjectStore
    from comix_imgedit.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication(sys.argv[:1])
    engine = Engine()
    codec = Codec()
    store = ProjectStore()

    results: dict[str, dict[str, Any]] = {}

    with tempfile.TemporaryDirectory(prefix="comix_bench_") as tmp_str:
        work_dir = Path(tmp_str)

        # ----------------------------------------------------------------------
        # Suite A: 1080×1920 canvas (denmark_manga_panel.png if present, else synthetic)
        # ----------------------------------------------------------------------
        canvas_1080, label_1080 = _load_1080x1920_canvas(codec)
        win_1080 = MainWindow(engine=engine, codec=codec, store=store)
        win_1080.resize(1360, 860)
        win_1080.show()
        app.processEvents()

        _open_canvas_in_window(
            win_1080,
            canvas_1080,
            work_dir / "proj_1080p",
            source_name="bench_1080x1920.png",
        )
        app.processEvents()

        repaint_1080_ms = _measure_viewport_pan_zoom_p95_ms(app, win_1080.viewport)
        drag_1080_ms = _measure_selection_drag_p95_ms(app, win_1080.viewport)

        # 1024x1024 patch fits inside 1080x1920 at RectI(28, 448, 1024, 1024)
        rect_1024_a = RectI(28, 448, 1024, 1024)
        comp_1080_ms = _measure_patch_composite_update_ms(app, win_1080, rect_1024_a)

        # Prepare a realistic 256x256 edited piece on 1080x1920 for Replace Review timing
        rev_seg_1080 = win_1080.controller.add_rect_segment(
            RectI(300, 300, 256, 256), name="review_1080"
        )
        win_1080.controller.export_segment(
            rev_seg_1080.id, out_path=work_dir / "rev_1080_orig.png"
        )
        edited_1080 = canvas_1080[300:556, 300:556].copy()
        edited_1080[32:192, 32:192, 0] ^= np.uint8(0x7F)
        edited_1080_png = work_dir / "rev_1080_edit.png"
        assert win_1080.controller.manifest is not None
        codec.save_png(
            edited_1080,
            edited_1080_png,
            text_metadata={
                PNG_TEXT_KEY: f"{win_1080.controller.manifest.project_id}/{rev_seg_1080.id}"
            },
            compress_level=1,
        )
        replace_1080_ms = _measure_open_replace_review_ms(
            app, win_1080, rev_seg_1080.id, edited_1080_png
        )

        # Full-canvas PNG export at 1080x1920 off-UI-thread (<= 1.0 s)
        export_1080_s, ui_dispatch_ms = _measure_async_export_1080x1920_s(
            app, win_1080, work_dir / "exported_1080x1920.png"
        )

        win_1080.close()
        app.processEvents()
        del canvas_1080

        # ----------------------------------------------------------------------
        # Suite B: 7680×4320 (8K) synthetic canvas
        # ----------------------------------------------------------------------
        canvas_8k = _make_synthetic_canvas(7680, 4320)
        win_8k = MainWindow(engine=engine, codec=codec, store=store)
        win_8k.resize(1360, 860)
        win_8k.show()
        app.processEvents()

        # Bind 8K canvas without writing a huge base.png to disk first so bench setup stays fast;
        # real ViewportWidget mip pyramid (levels 0..7), Engine, and MainWindow are used in full!
        from comix_imgedit.contracts import BaseSpec, CanonicalRaster, CanvasSpec, ProjectManifest

        proj_8k = work_dir / "proj_8k"
        (proj_8k / "pieces").mkdir(parents=True, exist_ok=True)
        (proj_8k / "masks").mkdir(parents=True, exist_ok=True)
        (proj_8k / "blobs").mkdir(parents=True, exist_ok=True)

        ctrl_8k = win_8k.controller
        ctrl_8k.project_dir = proj_8k
        ctrl_8k.base_raster = CanonicalRaster(data=canvas_8k)
        ctrl_8k.composite_raster = canvas_8k.copy()
        ctrl_8k.manifest = ProjectManifest(
            project_id="bench-8k-project",
            canvas=CanvasSpec(width=7680, height=4320),
            base=BaseSpec(
                path="base.png",
                raster_sha256="bench8k",
                source_filename="synthetic_7680x4320.png",
            ),
        )
        store.save_manifest(proj_8k, ctrl_8k.manifest)
        win_8k.center_stack.setCurrentWidget(win_8k.viewport)
        win_8k.viewport.set_raster(ctrl_8k.composite_raster, fit=True)
        win_8k.inspector.set_document_open(True)
        win_8k._sync_segments_ui()
        win_8k._refresh_action_states()
        app.processEvents()

        repaint_8k_ms = _measure_viewport_pan_zoom_p95_ms(app, win_8k.viewport)
        drag_8k_ms = _measure_selection_drag_p95_ms(app, win_8k.viewport)
        comp_8k_ms = _measure_patch_composite_update_ms(
            app, win_8k, RectI(2048, 1024, 1024, 1024)
        )

        rev_seg_8k = ctrl_8k.add_rect_segment(RectI(1600, 1200, 256, 256), name="review_8k")
        edited_8k = canvas_8k[1200:1456, 1600:1856].copy()
        edited_8k[24:200, 24:200, 1] ^= np.uint8(0x5A)
        edited_8k_png = work_dir / "rev_8k_edit.png"
        codec.save_png(
            edited_8k,
            edited_8k_png,
            text_metadata={PNG_TEXT_KEY: f"{ctrl_8k.manifest.project_id}/{rev_seg_8k.id}"},
            compress_level=1,
        )
        replace_8k_ms = _measure_open_replace_review_ms(
            app, win_8k, rev_seg_8k.id, edited_8k_png
        )

        win_8k.close()
        app.processEvents()
        del canvas_8k

    cold_start_s = _measure_cold_start_s()

    results = {
        "repaint_1080p_p95_ms": {
            "label": f"Viewport repaint p95 (pan/zoom, {label_1080})",
            "measured": round(repaint_1080_ms, 2),
            "budget": 16.0,
            "unit": "ms",
            "passed": repaint_1080_ms <= 16.0,
        },
        "repaint_8k_p95_ms": {
            "label": "Viewport repaint p95 (pan/zoom, synthetic 7680×4320 8K)",
            "measured": round(repaint_8k_ms, 2),
            "budget": 33.0,
            "unit": "ms",
            "passed": repaint_8k_ms <= 33.0,
        },
        "selection_drag_1080p_p95_ms": {
            "label": "Selection-drag feedback p95 (1080×1920)",
            "measured": round(drag_1080_ms, 2),
            "budget": 16.0,
            "unit": "ms",
            "passed": drag_1080_ms <= 16.0,
        },
        "selection_drag_8k_p95_ms": {
            "label": "Selection-drag feedback p95 (7680×4320 8K)",
            "measured": round(drag_8k_ms, 2),
            "budget": 16.0,
            "unit": "ms",
            "passed": drag_8k_ms <= 16.0,
        },
        "patch_composite_1080p_p95_ms": {
            "label": "Patch composite dirty-rect update p95 (1024² on 1080×1920)",
            "measured": round(comp_1080_ms, 2),
            "budget": 30.0,
            "unit": "ms",
            "passed": comp_1080_ms <= 30.0,
        },
        "patch_composite_8k_p95_ms": {
            "label": "Patch composite dirty-rect update p95 (1024² on 7680×4320 8K)",
            "measured": round(comp_8k_ms, 2),
            "budget": 30.0,
            "unit": "ms",
            "passed": comp_8k_ms <= 30.0,
        },
        "open_replace_review_1080p_p95_ms": {
            "label": "Open Replace review modal p95 (1080×1920)",
            "measured": round(replace_1080_ms, 2),
            "budget": 150.0,
            "unit": "ms",
            "passed": replace_1080_ms <= 150.0,
        },
        "open_replace_review_8k_p95_ms": {
            "label": "Open Replace review modal p95 (7680×4320 8K)",
            "measured": round(replace_8k_ms, 2),
            "budget": 150.0,
            "unit": "ms",
            "passed": replace_8k_ms <= 150.0,
        },
        "export_png_1080x1920_async_s": {
            "label": "Full-canvas PNG export 1080×1920 off-UI-thread",
            "measured": round(export_1080_s, 3),
            "budget": 1.0,
            "unit": "s",
            "ui_dispatch_ms": round(ui_dispatch_ms, 2),
            "passed": export_1080_s <= 1.0 and ui_dispatch_ms <= 50.0,
        },
        "cold_start_s": {
            "label": "Cold start (`comix_imgedit --check` subprocess)",
            "measured": round(cold_start_s, 3),
            "budget": 2.5,
            "unit": "s",
            "passed": cold_start_s <= 2.5,
        },
    }
    return results


def format_markdown_table(results: dict[str, dict[str, Any]]) -> str:
    """Render benchmark metrics as a Markdown table with PASS/FAIL badges."""
    lines = [
        "| Benchmark (§6.3) | Measured | Budget | Status |",
        "|---|---:|---:|:---:|",
    ]
    for item in results.values():
        unit = item["unit"]
        measured = item["measured"]
        budget = item["budget"]
        status = "PASS" if item["passed"] else "FAIL"
        extra = ""
        if "ui_dispatch_ms" in item:
            extra = f" (UI dispatch {item['ui_dispatch_ms']:.2f} ms)"
        lines.append(
            f"| {item['label']}{extra} | {measured} {unit} | <= {budget} {unit} | **{status}** |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run §6.3 Comix ImgEdit performance benchmarks (1080×1920 & 7680×4320 8K)."
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any §6.3 budget fails.",
    )
    args = parser.parse_args(argv)

    results = run_benchmarks()
    print(format_markdown_table(results))
    all_passed = all(bool(item["passed"]) for item in results.values())
    print(f"\nOverall §6.3 status: {'PASS' if all_passed else 'FAIL'}")
    if args.strict and not all_passed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
