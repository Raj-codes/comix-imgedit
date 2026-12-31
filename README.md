# Comix Fix (`comix-imgedit`)

<p align="left">
  <img src="assets/comix-fix.png" alt="Comix Fix icon" width="72" />
</p>

Windows-first, offline desktop app for cutting images into pixel-exact segments (rectangles, squares, ellipses, polygons, Bézier curves), resizing external assets to match segments directly (**Segment Resizer**), and protecting foreground subjects with non-destructive **Fog Masking** — edit pieces or backgrounds in Krita or any external editor and reinsert them with zero manual alignment.

## Screenshots

![Main window — rectangular Eyes selection ready to export](docs/screenshots/main_window.png)
![Replace review — in-context diff heatmap and validation before applying](docs/screenshots/replace_review.png)
![Multi-segment portrait retouching — rectangles, squares, and curved cheek patch](docs/screenshots/batch_segments.png)
![Foreground Protection / Fog Masking — frosted editing preview protecting subject while exporting opaque-white mask for background editing](docs/screenshots/fog_mask.png)
![Segment Resizer — side-by-side preview auto-matched to curved Cheek light segment with clipping mask overlay](docs/screenshots/segment_resizer.png)
![Manifest-only reconstruction coverage report](docs/screenshots/reconstruction_coverage.png)

## Quick Start

Run the packaged Windows executable (`comix-fix.exe` in the project root), or run from source:

```powershell
uv venv .venv --managed-python --python 3.12
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
.venv\Scripts\python.exe -m comix_imgedit
```

Build the standalone executable, run tests, lint, and benchmarks:

```powershell
.venv\Scripts\pyinstaller.exe --noconfirm comix-fix.spec
Copy-Item -Force dist\comix-fix.exe .\comix-fix.exe
.\comix-fix.exe

$env:QT_QPA_PLATFORM = "offscreen"
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\ruff.exe check .
.venv\Scripts\python.exe scripts/bench.py --strict
```

## Round-Trip Workflow

1. **Open** a PNG/JPEG (orientation resolved once into canonical straight-alpha RGBA8).
2. **Select** a region with `Rect (M)`, `Ellipse (E)`, `Polygon (P)`, `Bézier (B)`, `Freehand (L)`, or exact `X/Y/W/H` values in the right inspector.
3. **Export piece** (or **Export all pieces…** / **Generate… → Generate & Export All…** to create automatic tiles and save every segment PNG at once, or **Edit in Krita**, auto-detected from `B:\apps\Krita\bin\krita.exe`, standard folders, `PATH`, or `COMIX_KRITA_PATH`) to save native-size lossless PNGs into the output folder (default `B:\Graphics\Krita\comix-edit`). Use **Output folder** to open it in File Explorer or **Set output…** to change the path. Placement freezes on export.
4. **Edit & Save** in your external editor without changing canvas dimensions, then click **Replace…** (or drop the edited PNG onto the segment / let the Krita watcher open **Replace review** automatically). Inspect A/B (`Tab`), Swipe, or Diff heatmap, then click **Apply**.
5. **Export image** to write the lossless full-canvas PNG (pixels outside the mask remain bit-identical), or save `.cxproj/` / `.cxpz` bundles for multi-piece batch editing and base-free reconstruction. Select one or multiple segments and press **`Delete`** (or click **Delete** / **Delete all…**) to remove individual segments or clear the entire layout at once — choosing explicitly whether to keep the edited/replaced image or revert replaced segments back to the original (fully undoable).

## Foreground Protection / Fog Masking

1. Switch to **Fog Mask** mode on the top bar (`Segments` | `Fog Mask` | `Segment Resizer`). Manage **multiple independent fog masks** (`Fog 1`, `Fog 2`, `Fog 3`, …) with `+ New`, **Rename**, **Activate/Deactivate** checkboxes, and **Delete** (all undoable), and paint using **Brush (`G`)**, **Eraser (`X`)**, **Circle**, **Ellipse**, **Cloud Stamp**, **Polygon**, **Freehand**, **Rect**, **Expand / Contract**, or offline **Auto-mask subject**.
2. Toggle **Show Fog** or switch between **Fog Preview** (frosted editing veil + cyan contour for selected mask / soft violet for other active masks), **Opaque Export** (exact solid white preview), **Original**, and **Reconstructed**.
3. Choose export scope (**All active masks**, **Selected mask only**, or **Highlighted masks in list**) and click **Export opaque-white masked PNG** (or **Edit masked PNG in Krita**) — writes a lossless native-size PNG with protected pixels filled strictly with `(255, 255, 255, 255)` and stores an immutable protection snapshot for that export.
4. Edit the visible background externally, then click **Reimport edited background…** (retains the exact export protection geometry even if visible masks changed later!). If the edited background has different dimensions, Comix Fix never silently crops or stretches — choose **Resize & Reimport** to resize it to exact canvas dimensions inside **Segment Resizer** with live reconstructed foreground preview.
5. Disable **Show Fog** / switch to **Reconstructed** and click **Export final reconstructed PNG** — restores the exact original protected foreground over the edited background (default **Exact preservation** mode is pixel-identical; optional **Boundary blend** softens the inner edge). White export fog is never baked into the final image, and `.cxproj`/`.cxpz` saves retain all masks, snapshots, and background state.

## Segment Resizer

1. Switch to the **Segment Resizer** tab on the top bar (`Segments` | `Fog Mask` | `Segment Resizer`) and click **Import Image…** (or drag-and-drop any PNG/JPEG/WebP/BMP/TIFF) — or click **Choose Folder…** (or drop a folder) to scan all images in a directory, preview any file, and automatically pop up **Batch Replace N Matched Segments** whenever filenames match segment IDs or names (ideal for replacing an entire generated tile grid in one undoable step).
2. Target dimensions automatically match the currently selected segment's exact `W × H` — or select **Full Canvas · Fog Background** to resize an externally edited fog background to exact canvas dimensions with live foreground reconstruction preview (or enter custom manual dimensions with optional **Lock aspect ratio**).
3. Choose aspect-ratio handling (**Fit** with Transparent/White/Black padding, **Fill / Crop** with Center/Top/Bottom/Left/Right anchor, or **Stretch**) and resampling (**Lanczos**, **Bicubic**, **Bilinear**, **Nearest**, **Box**), with live **Resized Output** / **Original | Resized** comparison and **Preview segment mask** overlay for curved shapes.
4. Click **Save Resized PNG…** to write a lossless RGBA8 PNG locally, or click **Replace Selected Segment** to immediately insert the resized artwork into the original composition while preserving exact coordinates, shape, clipping mask, orientation, z-order, and `Ctrl+Z` / `Ctrl+Shift+Z` undo/redo.

## Obfuscate / Reverse (Transform & Scramble)

1. Switch to the **Obfuscate / Reverse** tab on the top bar (`Segments` | `Fog Mask` | `Segment Resizer` | `Obfuscate / Reverse`).
2. Choose **Main Canvas** or **Load External Image…** (e.g., to reverse a newly sketched PNG from Krita), toggle **Vertical Flip** (on by default) / **Horizontal Flip**, and select a lossless color mapping:
   - **RGB Channel Permutation (Preset):** 6 exact RGB permutations (`GBR`: `(R,G,B) → (G,B,R)` with exact inverse `BRG`, plus `GRB`, `RBG`, `BGR`, `RGB`).
   - **Full Color Randomize (Smooth · White/Black/Grey):** deterministic per-channel invert + separated modular shift (`SplitMix64`) that randomizes **every** color—including pure white, pure black, and all greys—into vivid chromatic colors while keeping forms smooth and 100% lossless.
   - **Seeded XOR + Bit-Rotation** or **Seeded 0–255 Bijective LUT:** deterministic `SplitMix64` (or custom XOR/bit-rot key) per-channel bijections with zero value loss.
3. Copy the compact **Recipe Code** (`CXOBF1:…`) or **Save JSON… / Load JSON…** to reuse the exact transform later on any external image. Alpha channel values stay untouched (spatially flipped alongside RGB only).
4. Click **Export Obfuscated / Restored Lossless PNG…** (native canvas size, lossless RGBA8 + ICC) or **Apply to Main Canvas** (fully undoable with `Ctrl+Z` / `Ctrl+Shift+Z`).

## Documentation

- User & Krita guide: [howtouse.md](howtouse.md)
- MCP server guide for AI agents: [mcp-notes.md](mcp-notes.md)
- Manifest format v1: [docs/manifest-v1.md](docs/manifest-v1.md) · JSON Schema: [docs/schema/manifest.v1.schema.json](docs/schema/manifest.v1.schema.json)
- Decisions & invariants: [docs/DECISIONS.md](docs/DECISIONS.md)
- Status, benchmarks & smoke test log: [docs/STATUS.md](docs/STATUS.md)

## Known Limitations

- Assigns ICC profiles rather than converting color spaces; non-sRGB images display accurately only in color-managed viewers.
- No automatic rotation, flip, or crop repair by design — Replace review in context is the safeguard.
- External editors may crop, resize, drop alpha, strip `tEXt` metadata, or discard RGB under `alpha == 0`; the app detects and rejects/flags mismatches rather than silently repairing them.
- JPEG sources are decoded once into `base.png`; other decoders may yield slightly different pixels.
- Canvases above ~16k×16k are untested. Batch ID matching is case-insensitive with lowercase IDs (`s0001`).
- Offline **Auto-mask subject** uses a local border-contrast/alpha heuristic with zero model downloads; refine fine hair or translucent edges manually with Brush/Eraser, and use Boundary blend only when soft transitions are desired (neither mode invents background pixels behind the foreground).
