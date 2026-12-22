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

        # 7. Foreground Protection / Fog Masking E2E through actual GUI MainWindow
        window.open_image_path(img_path)
        window.set_workspace_mode("fog")
        app.processEvents()
        # Multiple disconnected regions: irregular brush stroke + cloud stamp + rect
        assert window.apply_fog_brush([(60.0, 60.0), (80.0, 90.0)], 14.0, erase=False)
        assert window.apply_fog_shape("cloud", {"cx": 190.0, "cy": 120.0, "radius": 24.0})
        assert window.apply_fog_shape("rect", {"x": 16, "y": 130, "w": 24, "h": 24})
        app.processEvents()

        fog_mask = window.controller.fog_mask
        assert fog_mask is not None and int(np.count_nonzero(fog_mask)) > 0

        # Export opaque-white fog-masked PNG & verify solid white inside mask, verbatim outside
        fog_export_path = tmp / "fog_masked.png"
        assert window.export_fog_masked_to(fog_export_path) is not None
        exported_fog = codec.decode_image(fog_export_path).data
        assert exported_fog.shape == arr.shape
        prot = fog_mask > 0
        bg_only = ~prot
        assert np.all(exported_fog[prot] == np.array([255, 255, 255, 255], dtype=np.uint8))
        assert np.array_equal(exported_fog[bg_only], arr[bg_only])

        # Simulate external editor modifying entire canvas (both background and white-fog area)
        ext_edited = exported_fog.copy()
        ext_edited[..., 0] = np.bitwise_xor(ext_edited[..., 0], np.uint8(0x55))
        ext_edited[..., 1] = np.clip(ext_edited[..., 1].astype(np.int16) + 30, 0, 255).astype(
            np.uint8
        )
        ext_bg_path = tmp / "fog_bg_edited.png"
        codec.save_png(ext_edited, ext_bg_path)

        # Wrong-size background must be rejected cleanly without mutating state
        bad_bg_path = tmp / "fog_bg_bad_size.png"
        codec.save_png(ext_edited[:-2, :-2], bad_bg_path)
        assert window.trigger_fog_reimport_dialog(bad_bg_path, modal=False) is None
        assert window.controller.fog_edited_bg is None

        # Open FogReimportDialog in GUI and accept
        fog_dlg = window.trigger_fog_reimport_dialog(ext_bg_path, modal=False)
        assert fog_dlg is not None
        app.processEvents()
        fog_dlg.accept()
        app.processEvents()
        assert window.controller.fog_edited_bg is not None

        # Hide fog -> reveal original foreground over edited background -> export final
        window.fog_panel.show_fog_check.setChecked(False)
        window.controller.set_fog_view_mode("reconstructed")
        app.processEvents()
        fog_final_path = tmp / "fog_final.png"
        assert window.export_fog_final_to(fog_final_path) is not None
        final_arr = codec.decode_image(fog_final_path).data
        assert np.array_equal(final_arr[prot], arr[prot])
        assert np.array_equal(final_arr[bg_only], ext_edited[bg_only])

        # Verify project save/reopen preserves fog mask + edited background + exact reconstruction
        fog_proj = tmp / "fog_demo.cxproj"
        window.controller.save_project(fog_proj)
        window.open_project_path(fog_proj)
        assert window.controller.fog_mask is not None
        assert np.array_equal(window.controller.fog_mask, fog_mask)
        assert engine.rasters_equal(
            window.controller.get_fog_reconstructed_raster(), final_arr, "strict"
        )
        window.set_workspace_mode("segments")
        checks["fog_mask_roundtrip_and_reveal"] = "ok"

        # 8. Segment Resizer tab -> auto-match segment -> replace -> undo/redo -> lossless PNG
        window.open_image_path(img_path)
        rseg = window.add_rect_segment(RectI(24, 20, 48, 36), name="resizer_slot")
        assert rseg is not None
        ext_art = np.full((100, 160, 4), [220, 80, 140, 255], dtype=np.uint8)
        ext_art_path = tmp / "external_insert.png"
        codec.save_png(ext_art, ext_art_path)

        window.set_workspace_mode("resizer")
        app.processEvents()
        assert window.import_resizer_image(ext_art_path)
        assert (
            window.segment_resizer.width_spin.value(),
            window.segment_resizer.height_spin.value(),
        ) == (48, 36)
        saved_res_path = tmp / "resized_out.png"
        assert window.save_resized_image_to(saved_res_path) == saved_res_path
        assert codec.decode_image(saved_res_path).data.shape == (36, 48, 4)

        assert window.apply_resizer_to_segment(rseg.id) is not None
        app.processEvents()
        assert window.workspace_mode == "segments"
        comp_res = window.controller.composite_raster
        assert comp_res is not None
        assert np.all(comp_res[20:56, 24:72] == np.array([220, 80, 140, 255], dtype=np.uint8))
        # Outside pixels remain bit-identical to original
        assert np.array_equal(comp_res[:20, :], arr[:20, :])
        assert window.perform_undo()
        assert engine.rasters_equal(window.controller.composite_raster, arr, "strict")
        assert window.perform_redo()
        assert np.all(
            window.controller.composite_raster[20:56, 24:72]
            == np.array([220, 80, 140, 255], dtype=np.uint8)
        )
        checks["segment_resizer_roundtrip"] = "ok"

        # 9. Segment deletion (keep vs discard + undo/redo)
        del_ids = window.delete_segments_by_ids([rseg.id], keep_replacement_pixels=False)
        assert del_ids == [rseg.id] and len(window.controller.manifest.segments) == 0
        assert engine.rasters_equal(window.controller.composite_raster, arr, "strict")
        assert window.perform_undo()
        assert len(window.controller.manifest.segments) == 1
        assert np.all(
            window.controller.composite_raster[20:56, 24:72]
            == np.array([220, 80, 140, 255], dtype=np.uint8)
        )
        window.delete_segments_by_ids([rseg.id], keep_replacement_pixels=True)
        assert len(window.controller.manifest.segments) == 0
        assert np.all(
            window.controller.composite_raster[20:56, 24:72]
            == np.array([220, 80, 140, 255], dtype=np.uint8)
        )
        assert window.perform_undo()
        assert engine.rasters_equal(window.controller.base_raster.data, arr, "strict")
        checks["segment_deletion_keep_discard_undo"] = "ok"

        # 10. Multi-fog masks + export snapshot retention + Fog BG resize reimport
        window.open_image_path(img_path)
        window.set_workspace_mode("fog")
        f1 = window.controller.get_fog_mask_entries()[0]
        assert f1.name == "Fog 1"
        window.apply_fog_shape("rect", {"x": 20, "y": 20, "w": 40, "h": 40})
        f2 = window.controller.add_fog_mask()
        assert f2.name == "Fog 2"
        window.apply_fog_shape("rect", {"x": 140, "y": 80, "w": 40, "h": 40})

        # Export ONLY Fog 1, then deactivate Fog 1 so only Fog 2 is active
        f1_exp_path = tmp / "fog1_only.png"
        assert window.export_fog_masked_to(f1_exp_path, scope="multi", mask_ids=[f1.id])
        window.controller.set_fog_mask_active(f1.id, False)

        # Create a different-size externally edited background (e.g. 2x resolution 512x384)
        big_bg = np.full((384, 512, 4), [35, 160, 95, 255], dtype=np.uint8)
        big_bg_path = tmp / "big_bg_edit.png"
        codec.save_png(big_bg, big_bg_path)

        assert window.open_fog_background_in_resizer(big_bg_path)
        assert window.workspace_mode == "resizer"
        assert window.segment_resizer.is_fog_bg_target
        assert window.apply_resizer_as_fog_background()
        app.processEvents()
        assert window.workspace_mode == "fog"
        recon = window.controller.get_fog_reconstructed_raster()
        # Even though Fog 1 was deactivated after export, Fog 1's export geometry is preserved!
        assert np.array_equal(recon[20:60, 20:60], arr[20:60, 20:60])
        # Fog 2's area was NOT in the Fog 1 export, so it receives the edited resized background!
        assert np.all(recon[80:120, 140:180] == np.array([35, 160, 95, 255], dtype=np.uint8))
        checks["multi_fog_and_fog_bg_resize_reimport"] = "ok"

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
