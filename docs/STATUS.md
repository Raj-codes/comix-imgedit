# Project Status — Comix ImgEdit

**Current phase:** Phase 3 [V1] + MCP Server + Foreground Protection / Fog Masking complete
**Repo:** https://github.com/Raj-codes/comix-imgedit (public)

## Done
- **Phase 0:** Git repo (`main`), standalone `uv`-managed Python 3.12.16 venv (avoids Anaconda MSVC DLL conflict), frozen `contracts.py`, `manifest.v1.schema.json`, `fakes.py`, boundary checks.
- **Phase 1 (`v0.1.0`):** Exact rect patch round-trip, `core/{geometry,hashing,compositor}.py`, `io/{codecs,manifest,store}.py`, `app/{document,krita}.py`, dark PySide6 UI (`viewport`, `inspector`, `replace_review`, `main_window`).
- **Phase 2 (`v0.2.0`):** `core/{rasterizer,masks,ownership}.py` (canonicalized top-left nonzero scanline, pixel-center ellipse, Cut, 16-bit ownership map, base-free rebuild), `io/{bundle,batch}.py` (`.cxpz` zip w/ zip-slip guard, 16-bit ownership PNG, stem ID batch matching), vector/cut tools, `BatchSummaryDialog`, `ReconstructionDialog`, `docs/manifest-v1.md`.
- **Phase 3 (`v0.3.0`):**
  - `core/prng.py` (`SplitMix64`), `core/generators.py` (Grid A4 remainder, Tile A5 partial/merge, seeded BSP, seeded cubic Bézier Jigsaw), opt-in patch feather (premultiplied float32 strictly inside binary mask, disabled in partition mode), opt-in context margin (`export_rect` clamped to canvas).
  - `ui/generator_panel.py` (`GeneratorDialog`), edge snapping, ROI overlay, min/max size constraints, two-line segment cards (zero truncation).
  - `scripts/bench.py`, `scripts/make_screenshots.py` (4 realistic portrait screenshots on `image_6139b41b.png`, all `<= 300 KB`), `scripts/make_icon.py` (`assets/comix-fix.ico` / `.png`), `tests/acceptance/golden_hashes.json`, `comix-fix.spec` (`dist/comix-fix/comix-fix.exe` with embedded icon, verified in real Windows GUI mode via `--check` and `--self-test` after filtering Conda `icu*.dll` from PyInstaller binaries).
  - **Tests:** `182 passed, 0 skipped` (all `AT-01..AT-16` passing including live Krita CLI round trip against `B:\apps\Krita\bin\krita.exe`). `ruff check .`: clean.
- **Post-V1 Extensions (Output folder, MCP Server, Foreground Protection / Fog Masking):**
  - Output folder toolbar controls (`Output folder` Explorer launcher + `Set output…`, default `B:\Graphics\Krita\comix-edit`, persisted via `QSettings`), standalone `comix-fix.exe` in project root, `howtouse.md`, headless Qt-free MCP server (`src/comix_imgedit/mcp_server.py`, 25 tools, `mcp-notes.md`).
  - **Foreground Protection / Fog Masking (`core/fog_mask.py`, `ui/fog_panel.py`, `Segments | Fog Mask` mode):** non-destructive brush, eraser, circle, ellipse, cloud stamp, polygon, freehand, rect, expand/contract, offline border-contrast/alpha auto-masking, frosted editing preview vs solid-white opaque export preview, `FogReimportDialog` with strict dimension/orientation validation, exact preservation (default, pixel-identical) vs opt-in boundary blend, `.cxproj`/`.cxpz` persistence (`fog/protection.mask.png` + `manifest.fog_mask`), and 6 MCP fog tools.
  - **Tests:** `197 passed, 0 skipped`, `ruff check .` clean, and frozen `T:\Projects\comix-imgedit\comix-fix.exe` verified on real Windows GUI (`--check` + `--self-test` 6/6 checks including `fog_mask_roundtrip_and_reveal`).
  - **Real-Time Fog Icons & Zero-Latency Painting (`ui/tool_icons.py`, `viewport.py`):** Procedural vector icons across all rails/panels, exact-scale on-canvas Brush/Eraser/Cloud footprints + floating tool icon badges, separate live fog overlay buffer with ROI-only updates (`< 8 ms` move latency at 1080×1920), cropped delta undo, and vectorized `morph_mask`.
  - **Segment Resizer Tab (`core/resizer.py`, `ui/segment_resizer.py`):** Dedicated top-bar tab to import external images, resize to manual pixel dimensions or auto-match the selected segment's exact `W × H` (`Fit`, `Fill / Crop` with anchor alignment, `Stretch`; `Lanczos`, `Bicubic`, `Bilinear`, `Nearest`, `Box` with premultiplied-alpha-safe resampling), preview single or side-by-side with curved mask overlay, save lossless PNG, or immediately replace the selected segment non-destructively (preserving coordinates, shape, mask, orientation, z-order, undo/redo, and `.cxproj`/`.cxpz` persistence).
  - **Latest Verification:** `211 passed, 0 skipped`, `ruff check .` clean, frozen `T:\Projects\comix-imgedit\comix-fix.exe` verified natively on Windows (`--check` + `--self-test` 9/9 checks including `segment_resizer_roundtrip`, `segment_deletion_keep_discard_undo`, and `multi_fog_and_fog_bg_resize_reimport`).
  - **Multi-Fog Masks, Fog BG Resizing & Segment Deletion:**
    - Full-canvas Fog Background resizing integrated into **Segment Resizer** (never silently crops/stretches; live reconstructed foreground preview; explicit Fit/Fill/Stretch + resampling).
    - Multiple independent fog masks (`Fog 1`, `Fog 2`, …) with add/select/rename/activate/deactivate/delete, export scopes (one, multiple highlighted, or all active), consistent overlapping binary union, immutable export protection snapshots retained on reimport even if visible masks change, and automatic migration of legacy single-mask `.cxproj` projects.
    - Individual & multi-segment deletion from canvas (`Del`/`Backspace`/right-click) or segment list (`Delete` button/`Del`/right-click) with explicit **Keep edited pixels** vs **Discard replacement** choice dialog and full undo/redo.

## §6.3 Performance Benchmarks (`scripts/bench.py --strict`)

| Benchmark (§6.3) | Measured | Budget | Status |
|---|---:|---:|:---:|
| Viewport repaint p95 (pan/zoom, `denmark_manga_panel.png` 1080×1920) | 1.12 ms | <= 16.0 ms | **PASS** |
| Viewport repaint p95 (pan/zoom, synthetic 7680×4320 8K) | 1.80 ms | <= 33.0 ms | **PASS** |
| Selection-drag feedback p95 (1080×1920) | 1.40 ms | <= 16.0 ms | **PASS** |
| Selection-drag feedback p95 (7680×4320 8K) | 1.30 ms | <= 16.0 ms | **PASS** |
| Patch composite dirty-rect update p95 (1024² on 1080×1920) | 15.15 ms | <= 30.0 ms | **PASS** |
| Patch composite dirty-rect update p95 (1024² on 7680×4320 8K) | 15.84 ms | <= 30.0 ms | **PASS** |
| Open Replace review modal p95 (1080×1920) | 8.38 ms | <= 150.0 ms | **PASS** |
| Open Replace review modal p95 (7680×4320 8K) | 9.44 ms | <= 150.0 ms | **PASS** |
| Full-canvas PNG export 1080×1920 off-UI-thread (UI dispatch 1.41 ms) | 0.154 s | <= 1.0 s | **PASS** |
| Cold start (`comix_imgedit --check` subprocess) | 0.451 s | <= 2.5 s | **PASS** |

## Smoke Test Log
- **Phase 1:** `(640, 300, 32, 32)` on `denmark_manga_panel.png`, 1-px edit landed strictly at `(651, 307)`; 31×32 crop rejected with `E_SIZE_MISMATCH`.
- **Phase 2:** Bézier cheek mask (`area=17,144 px`) saved to `.cxproj` on `denmark_manga_panel.png`, `base.png` deleted, reloaded (`base=None`), verified `E_INCOMPLETE_COVERAGE`.
- **Phase 3:** 512×512 4×4 jigsaw strict rebuild (`sum(masks) == 1`, zero seams, alpha-0 RGB preserved); AT-08 golden hashes verified across subprocess restarts; PyInstaller EXE build checked.

## Next Steps (`[LATER]`)
- LittleCMS color-managed ICC conversion, full 16-bit RGBA pipeline, TIFF/PSD/KRA native import, GPU acceleration if >16k canvases require it, Comic Studio integration.
