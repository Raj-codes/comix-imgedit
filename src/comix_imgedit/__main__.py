"""CLI entry point for Comix ImgEdit / comix-fix."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path


def _resolve_app_icon_path() -> Path | None:
    roots: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(Path(meipass))
    roots.append(Path(__file__).resolve().parents[2])
    for root in roots:
        for rel in ("assets/comix-fix.ico", "assets/comix-fix.png"):
            cand = root / rel
            if cand.is_file():
                return cand
    return None


def build_main_window():
    from PySide6.QtGui import QIcon

    from comix_imgedit.core import Engine
    from comix_imgedit.io import Codec, ProjectStore
    from comix_imgedit.ui.main_window import MainWindow

    win = MainWindow(engine=Engine(), codec=Codec(), store=ProjectStore())
    icon_path = _resolve_app_icon_path()
    if icon_path is not None:
        win.setWindowIcon(QIcon(str(icon_path)))
    return win


def _run_self_test(window, app, out_json: Path | None) -> int:
    """Exercise full end-to-end app workflow inside the packaged executable."""
    import numpy as np

    from comix_imgedit.contracts import ComixError, ErrorCode, RectI
    from comix_imgedit.core import (
        Engine,
        generate_jigsaw_grid,
        rasterize_path,
        reconstruct_canvas,
        tight_bbox_from_mask,
    )
    from comix_imgedit.io import Codec, export_bundle, import_bundle

    checks: dict[str, str] = {}
    engine = Engine()
    codec = Codec()

    with tempfile.TemporaryDirectory(prefix="comix_fix_selftest_") as td:
        tmp = Path(td)

        # 1. Synthetic unique RGBA8 image with alpha 0 + nonzero RGB
        w, h = 256, 192
        xs = np.arange(w, dtype=np.uint16)[None, :]
        ys = np.arange(h, dtype=np.uint16)[:, None]
        arr = np.empty((h, w, 4), dtype=np.uint8)
        arr[..., 0] = (xs & 0xFF).astype(np.uint8)
        arr[..., 1] = (ys & 0xFF).astype(np.uint8)
        arr[..., 2] = ((xs ^ ys) & 0xFF).astype(np.uint8)
        arr[..., 3] = np.where((xs + ys) % 7 == 0, 0, 255).astype(np.uint8)
        img_path = tmp / "sample.png"
        codec.save_png(arr, img_path)

        # 2. Open in MainWindow & paint
        window.resize(1280, 780)
        window.show()
        window.open_image_path(img_path)
        app.processEvents()
        window.repaint()
        checks["window_open_paint"] = "ok"

        # 3. Rect export -> edit 1 pixel -> ReplaceReviewDialog -> Apply -> Undo/Redo
        seg = window.controller.add_rect_segment(RectI(40, 30, 32, 24), name="patch")
        piece_path = window.controller.export_segment(seg.id)
        orig_piece = codec.decode_image(piece_path).data
        assert engine.rasters_equal(orig_piece, arr[30:54, 40:72], "strict")

        edited = orig_piece.copy()
        edited[5, 7] = np.array([255, 0, 128, 255], dtype=np.uint8)
        edited_path = tmp / "edited.png"
        codec.save_png(edited, edited_path)

        dlg = window.build_replace_dialog(edited_path, seg_id=seg.id)
        assert dlg is not None
        dlg.show()
        app.processEvents()
        dlg.close()

        repl, stats = window.controller.prepare_replace(seg.id, edited_path)
        assert stats.changed_inside_mask == 1 and stats.changed_outside_mask == 0
        window.controller.apply_replace(seg.id, repl, edited_path.name)
        assert np.array_equal(
            window.controller.composite_raster[35, 47],
            np.array([255, 0, 128, 255], dtype=np.uint8),
        )
        window.controller.undo()
        assert engine.rasters_equal(window.controller.composite_raster, arr, "strict")
        window.controller.redo()
        assert np.array_equal(
            window.controller.composite_raster[35, 47],
            np.array([255, 0, 128, 255], dtype=np.uint8),
        )
        checks["rect_roundtrip_review_undo"] = "ok"

        # 4. Wrong-size rejection
        bad_path = tmp / "bad_size.png"
        codec.save_png(orig_piece[:, :-1], bad_path)
        try:
            window.controller.prepare_replace(seg.id, bad_path)
            raise AssertionError("Expected E_SIZE_MISMATCH")
        except ComixError as err:
            assert err.code is ErrorCode.E_SIZE_MISMATCH
        checks["size_mismatch_reject"] = "ok"

        # 5. Curved Bezier mask + .cxproj/.cxpz bundle round-trip
        cmds = [
            ["M", 120.0, 60.0],
            ["C", 160.0, 40.0, 200.0, 80.0, 180.0, 130.0],
            ["C", 150.0, 160.0, 100.0, 120.0, 120.0, 60.0],
            ["Z"],
        ]
        full_m = rasterize_path(cmds, w, h)
        bbox, _crop_m = tight_bbox_from_mask(full_m)
        assert bbox.area > 0
        proj_dir = tmp / "demo.cxproj"
        window.controller.save_project(proj_dir)
        bundle_path = tmp / "demo.cxpz"
        export_bundle(proj_dir, bundle_path)
        extracted = import_bundle(bundle_path, tmp / "extracted")
        window.controller.open_project(extracted)
        checks["bezier_and_bundle"] = "ok"

        # 6. Seeded Jigsaw partition + strict base-free reconstruction + incomplete guard
        own, _id_tbl, jig_segs, jig_masks, _spec = generate_jigsaw_grid(w, h, 3, 3, seed=20261220)
        assert np.all(own > 0)
        jig_patches = {
            s.id: engine.extract_patch(arr, s.export_rect, mask=jig_masks[s.id], bbox=s.bbox)
            for s in jig_segs
        }
        rebuilt, report = reconstruct_canvas(w, h, jig_segs, jig_patches, jig_masks)
        assert report.is_complete and engine.rasters_equal(rebuilt, arr, "strict")

        jig_patches.pop(jig_segs[0].id)
        try:
            reconstruct_canvas(w, h, jig_segs, jig_patches, jig_masks, allow_incomplete=False)
            raise AssertionError("Expected E_INCOMPLETE_COVERAGE")
        except ComixError as err:
            assert err.code is ErrorCode.E_INCOMPLETE_COVERAGE
        checks["jigsaw_and_reconstruction"] = "ok"

    payload = {
        "status": "PASS",
        "frozen": bool(getattr(sys, "frozen", False)),
        "executable": sys.executable,
        "checks": checks,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    else:
        print(json.dumps(payload))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="comix-fix")
    parser.add_argument(
        "path",
        nargs="?",
        default=None,
        help="Optional image or .cxproj/.cxpz project path to open at startup.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify Qt window construction and exit immediately.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run end-to-end in-process functional self-test and exit.",
    )
    parser.add_argument(
        "--self-test-out",
        type=Path,
        default=None,
        help="Optional JSON output file for --self-test results (useful for GUI-subsystem EXE).",
    )
    args = parser.parse_args(argv)

    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv[:1])
    window = build_main_window()

    if args.self_test:
        try:
            return _run_self_test(window, app, args.self_test_out)
        finally:
            window.close()

    if args.check:
        window.close()
        return 0

    if args.path:
        target = Path(args.path)
        if target.is_dir() or target.suffix.lower() == ".cxproj":
            window.open_project_path(target)
        elif target.is_file():
            window.open_image_path(target)

    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
