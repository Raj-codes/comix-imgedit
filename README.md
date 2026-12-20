# Comix ImgEdit

Windows-first, offline desktop app for cutting images into pixel-exact segments, editing pieces in Krita, and reinserting them with zero alignment drift.

## Screenshots

![Main window with selection and inspector](docs/screenshots/main_window.png)
![Replace review modal with diff heatmap](docs/screenshots/replace_review.png)
![Multi-segment batch list with mixed shapes and status chips](docs/screenshots/batch_segments.png)
![Seeded cubic Bezier jigsaw partition](docs/screenshots/jigsaw_partition.png)
![Manifest-only reconstruction coverage report](docs/screenshots/reconstruction_coverage.png)

## Quick Start

```powershell
uv venv .venv --managed-python --python 3.12
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
.venv\Scripts\python.exe -m comix_imgedit
```

Run tests, lint, benchmarks, and packaging:

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\ruff.exe check .
.venv\Scripts\python.exe scripts/bench.py --strict
.venv\Scripts\pyinstaller.exe --noconfirm comix-fix.spec
dist\comix-fix\comix-fix.exe
```

## Workflow

1. **Open** a PNG/JPEG (EXIF orientation resolved once into canonical straight-alpha RGBA8).
2. **Segment** with manual tools (`Rect`, `Ellipse`, `Polygon`, `Bézier`, `Freehand`, `Cut`), exact integer inspector inputs, or **Generate…** (Grid, Tile, seeded BSP, seeded Jigsaw).
3. **Export piece** (or **Export all**) to native-size lossless PNGs with separate authoritative masks; placement freezes permanently on export.
4. **Edit in Krita** and save — the app watches the file, opens **Replace review** (A/B `Tab`, Swipe, Diff heatmap), validates size/ID/profile, and applies non-destructively over the locked base.
5. **Save / Rebuild** — save `.cxproj/` or portable `.cxpz` bundles, undo/redo via content-addressed blobs, and reconstruct the full canvas even when `base.png` is absent (with explicit coverage reporting).

## Documentation

- Manifest format v1: [docs/manifest-v1.md](docs/manifest-v1.md) · JSON Schema: [docs/schema/manifest.v1.schema.json](docs/schema/manifest.v1.schema.json)
- Decisions & invariants: [docs/DECISIONS.md](docs/DECISIONS.md)
- Status, benchmarks & smoke test log: [docs/STATUS.md](docs/STATUS.md)

## Known Limitations

- Assigns ICC profiles rather than converting color spaces; non-sRGB images display accurately only in color-managed viewers.
- No automatic rotation, flip, or crop repair by design — Replace review in context is the safeguard.
- External editors may crop, resize, drop alpha, strip `tEXt` metadata, or discard RGB under `alpha == 0`; the app detects and rejects/flags mismatches rather than silently repairing them.
- JPEG sources are decoded once into `base.png`; other decoders may yield slightly different pixels.
- Memory scales linearly with canvas size; canvases above ~16k×16k are untested.
- Batch ID matching is case-insensitive with lowercase IDs (`s0001`).
