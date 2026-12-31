# How to Use Comix Fix (`comix-imgedit`)

**Comix Fix** cuts an image into pixel-exact segments (rectangles, squares, ellipses, polygons, Bézier curves, or full-canvas layouts), exports native-size lossless PNG pieces for editing in Krita or any image editor, and reinserts them at the exact original coordinates with zero manual alignment.

---

## 1. Launch the App

- **Standalone Windows EXE (easiest):** double-click `comix-fix.exe` in this folder (`T:\Projects\comix-imgedit\comix-fix.exe`).
  - You can also drag an image or `.cxproj` folder onto `comix-fix.exe`, or launch from PowerShell: `.\comix-fix.exe path\to\image.png`.
- **From source:**
  ```powershell
  .venv\Scripts\python.exe -m comix_imgedit
  ```

---

## 2. Quick Round-Trip: Cut → Edit Externally → Reinsert

1. **Open an image:** Click **Open** (top-left) or drag-and-drop a PNG/JPEG onto the window.
   - EXIF orientation is resolved once on import into canonical straight-alpha `RGBA8`.
2. **Select a region:**
   - Press **`M`** (**Rect**) and drag on the canvas, **or**
   - Type exact integer **`X`, `Y`, `W`, `H`** coordinates in the right **Placement (px)** panel and click **Create rect** / **Apply**.
   - Your segment appears in the **Segments** list (e.g., `s0001`).
   - While a segment is in **Draft** state you can drag its handles, nudge it with **Arrow keys** (`1 px`) or **`Shift + Arrow`** (`10 px`), or **Cut** (`C`) it into two adjacent pieces.
3. **Export the piece:**
   - **Option A — Direct Krita round trip (fastest):** Select `s0001` and click **Edit in Krita**.
     - Exports `s0001.png` at native pixel size into your output folder (default: `B:\Graphics\Krita\comix-edit\s0001.png`), launches Krita automatically, and watches the file for saves.
   - **Option B — Any external editor:** Click **Export piece** to save `s0001.png` (defaults to `B:\Graphics\Krita\comix-edit\`).
   - *Note:* Exporting **freezes** that segment's placement permanently so coordinates can never drift. To make a moved/resized copy later, click **Duplicate as new segment**.
4. **Edit in Krita (or Photoshop / CSP / GIMP):**
   - Paint, relight, or retouch inside the exported PNG.
   - **Hard rule:** Keep the **exact same pixel width × height** (do not crop, resize, or auto-trim transparent margins). Save as PNG.
5. **Reinsert into the original image:**
   - **From Krita:** Just press `Ctrl+S` in Krita — Comix Fix detects the save (~300 ms debounce for Krita's atomic temp-file rename) and automatically opens **Replace review**.
   - **From any other editor:** Click **Replace…** on the top bar (or drag-and-drop the edited PNG onto the segment on the canvas).
   - Inspect your edit **in context** using:
     - **`A/B (Tab)`** — toggle before/after
     - **`Swipe`** — drag divider across the patch
     - **`Diff heatmap`** — red = changed pixels inside mask; yellow = changed pixels outside mask *(will be ignored)*
   - Check the validation stats (dimensions, bit depth, ICC profile) and click **Apply**.
6. **Save final image:**
   - Click **Export image** to write the lossless full-canvas PNG (defaults to `B:\Graphics\Krita\comix-edit\<name>_edited.png`).
   - Every pixel outside your mask stays **bit-identical** to the locked base image.
   - Press **`Ctrl+Z`** / **`Ctrl+Shift+Z`** at any time to undo or redo replacements.

---

## 3. Buttons, Panels & Keyboard Shortcuts

### Primary Top Bar (workflow order)
| Button | Action |
|---|---|
| **Open** | Open a PNG/JPEG canvas (prompts before lossy 16-bit downconversion). |
| **Export piece** | Export the selected segment to a native-size lossless PNG (`s0001.png`). |
| **Edit in Krita** | Export to the output folder, launch Krita with the piece, and watch for saves. |
| **Replace…** | Pick an edited PNG for the selected segment and open **Replace review**. |
| **Export image** | Export the full composited canvas as a lossless RGBA8 PNG (in Fog Mask mode, exports the reconstructed foreground + edited background). |
| **Segments \| Fog Mask \| Segment Resizer \| Obfuscate / Reverse** | Switch seamlessly between piece segmentation, Foreground Protection / Fog Masking, external-image Segment Resizer, and lossless Obfuscate / Reverse transforms. |
| **Undo / Redo** | Reversible undo/redo (`Ctrl+Z` / `Ctrl+Shift+Z`, `Ctrl+Y`) for segment replacements, fog mask edits, and background reimports. |

### Secondary Bar (Project, Batch, Layouts & Output Folder)
| Button | Action |
|---|---|
| **Save .cxproj** | Save the project folder (`manifest.json`, `base.png`, `pieces/`, `masks/`, `blobs/`). |
| **Open .cxproj** | Reopen a project folder (works even if `base.png` was deleted → Reconstruction mode). |
| **Export .cxpz** | Package the project into a single portable ZIP bundle (`.cxpz`). |
| **Export all pieces…** | Batch-export every created segment piece at once (`s0001.png`, `s0002.png`, …, plus `<id>.mask.png` for non-rect shapes) into a chosen folder. Also available right below the **Segments** list in the right inspector (`Export all N pieces…`). |
| **Import folder** | Batch-import edited PNGs matched strictly by segment ID in the filename stem (e.g. `s0001.png`, `cheek_s0002_v2.png`) and display a **Batch Summary** (Matched / Unchanged / Unmatched / Rejected). |
| **Generate…** | Create a full-canvas or ROI partition layout (`Grid rows×cols`, `Grid tile size`, `Seeded BSP rectangles`, or `Seeded jigsaw grid`) with zero gaps and zero overlaps. Click **Generate layout** to inspect first, or **Generate & Export All…** to generate every tile and save all piece PNGs at once in one step. |
| **Rebuild** | Reconstruct the full canvas purely from exported pieces + manifest (even without `base.png`), showing the **Coverage Report** and explicit **Allow incomplete** guard. |
| **Output folder** | Open the active output folder directly in Windows File Explorer. |
| **Set output…** | Change and remember the default output folder (default: `B:\Graphics\Krita\comix-edit`). |

### Left Tool Rail & Navigation Shortcuts
| Tool / Action | Shortcut | Notes |
|---|---|---|
| **Select** | `V` | Pick, move, or resize Draft segments. |
| **Rect** | `M` | Drag canonical integer rectangles. |
| **Pan** | Hold `Space` + drag (or Middle-click) | Pan viewport without altering image coordinates. |
| **Ellipse** | `E` | Drag curved oval patch (authoritative pixel-center mask). |
| **Polygon** | `P` | Click vertices; press `Enter` or double-click to close. |
| **Bézier** | `B` | Click/drag tangent handles; press `Enter` to close. |
| **Freehand** | `L` | Draw freehand closed contour. |
| **Cut** | `C` | Draw a cut line across a Draft segment to split it into two seamless complementary pieces. |
| **Zoom** | `Ctrl + Mouse Wheel` | Cursor-centered zoom (nearest-neighbor ≥ 100%, pixel grid ≥ 800%). |
| **Fit / 100%** | `0` / `1` | Fit entire canvas or jump to 1:1 native pixel scale. |
| **Nudge Draft** | `Arrow` / `Shift + Arrow` | Move Draft segment by `1 px` or `10 px`. |

### Right Inspector
- **Placement (px):** Exact integer `X`, `Y`, `W`, `H` spinboxes (out-of-bounds or zero-area inputs are rejected with an inline error — never silently clamped). Shows segment kind badge, mask `area_px`, `Z` order, and **Locked · Exported** badge once frozen.
- **Patch Options (Opt-In):**
  - **Feather (`px`):** Default **OFF**. Softens edges strictly *inside* the binary mask in patch mode (automatically disabled in `partition` mode to prevent seams).
  - **Context margin (`px`):** Default `0`. Exports extra surrounding pixels so you can see context while painting, while compositing strictly inside the original inner mask.
- **Constraints:** **Snap to edges** (snaps drags to neighboring segment edges), **Min / Max size**, and **Set ROI / Clear** (restricts tools and generators to a region of interest).
- **Segments List:** Thumbnail, ID & name, shape kind, dimensions & pixel area, `Up ↑` / `Down ↓` z-order controls, **`Delete`** button (supports single or `Ctrl`/`Shift` multi-selection, `Del`/`Backspace` key on canvas or list, and right-click context menu), status chips (`Draft · Exported · Edited · Replaced · Missing · Rejected`), and a bottom action bar with **`Export all N pieces…`** and **`Delete all…`** (clears the entire segment layout at once — choosing explicitly between **Delete segment layout only (keep edited/replaced image)** and **Delete segment layout & revert replaced segments to original**, both undoable with `Ctrl+Z` and resetting numbering cleanly to `s0001`).

---

## 3.5. Foreground Protection / Fog Masking Mode

Use **Fog Mask** mode when you want to edit the **background** of an image in Krita or another external editor while keeping one or more foreground subjects (e.g., a character standing in a kitchen) 100% protected at their exact original coordinates:

1. Click **Fog Mask** on the top bar (next to **Segments**). Your existing segments stay untouched.
2. **Manage multiple independent fog masks (`FOG MASKS` list):**
   - Click **`+ New`** to create auto-named masks (`Fog 1`, `Fog 2`, `Fog 3`, …), double-click or click **Rename**, toggle each mask's **Active** checkbox independently, or **Delete** a mask (all undoable with `Ctrl+Z`).
   - Overlapping active masks combine consistently via binary union; painting/erasing edits only the currently selected mask (cyan contour) while other active masks remain visible (soft violet contour).
   - **Tools (`FOG TOOLS` rail):** `Brush (G)`, `Eraser (X)`, `Circle`, `Ellipse (E)`, `Cloud Stamp`, `Polygon (P)`, `Freehand (L)`, `Rect (M)`, `Pan`, plus `[` / `]` to resize brush/stamp on the fly.
   - **Refinement:** Use **Expand +** / **Contract −** (`1–64 px`), offline **Auto-mask subject**, **Clear**, and `Ctrl+Z` / `Ctrl+Shift+Z` undo/redo.
3. **Preview clearly before exporting:**
   - **Fog Preview (default):** Translucent frosted white veil + cyan contour so you can still see the subject while refining the mask.
   - **Opaque Export:** Shows the exact solid white `(255, 255, 255, 255)` pixels that will be written to the exported PNG.
   - **Original:** Shows the untouched immutable original image.
   - **Reconstructed** (or uncheck **Show Fog**): Reveals the protected original foreground over your edited background with zero fog.
4. **Export & edit the background:**
   - Choose **Export masks**: **All active masks**, **Selected mask only**, or **Highlighted masks in list** (multi-select with `Ctrl`/`Shift`).
   - Click **1. Export opaque-white masked PNG** (or **Edit masked PNG in Krita** for auto-launch + live save watching).
   - The exported lossless PNG has the exact original canvas dimensions, visible background untouched, and concealed subjects replaced with opaque white `(255, 255, 255, 255)`. An immutable export protection snapshot is saved automatically so reimporting retains that export's exact protection geometry even if visible masks change later.
5. **Reimport (or Resize & Reimport) & reveal:**
   - Click **2. Reimport edited background…** (opens automatically on Krita `Ctrl+S`).
   - If the edited background has different pixel dimensions, Comix Fix never silently crops or stretches it — it offers to open the file in **Segment Resizer** (**Full Canvas · Fog Background** mode) where you choose **Fit**, **Fill / Crop**, or **Stretch** + resampling with a live reconstructed foreground preview before applying (or click **Resize & Reimport background…** directly).
   - Dimensions and canonical orientation are strictly validated (mismatches are rejected with `E_SIZE_MISMATCH` rather than stretched). Inspect **Reconstructed (After)**, **Before (`Tab`)**, and **Diff Heatmap** (green = background edits, amber = ignored edits inside protected mask), then click **Apply background**.
   - Choose **Exact preservation (pixel-identical)** *(default)* or opt-in **Boundary blend** (`1–24 px` interior feather).
   - Uncheck **Show Fog** (or click **Reconstructed**) to reveal your original foreground over the edited background, then click **3. Export final reconstructed PNG**. White export fog is **never** baked into the output.
6. **Save & reopen:** Saving as `.cxproj` or `.cxpz` persists the original raster, native-resolution protection mask (`fog/protection.mask.png`), reimported background blob, visibility, view mode, and boundary blend settings.

---

## 3.6. Segment Resizer Tab

Use the **Segment Resizer** tab when you want to import an external image (for example, a replacement background panel, prop, or edited artwork at a different resolution) and resize it to either custom pixel dimensions or the exact width and height of a selected segment:

1. Click **Segment Resizer** on the top bar (`Segments` | `Fog Mask` | `Segment Resizer`). Your main canvas pan/zoom and selections stay preserved.
2. **Import an external image or folder:**
   - **Single image:** Click **Import Image…** or drag-and-drop a PNG/JPEG onto the preview canvas. Original pixel dimensions and aspect ratio appear immediately.
   - **Batch folder (replace an entire grid at once):** Click **Choose Folder…** (or drag-and-drop a folder onto the preview canvas). A **Folder Images** drawer lists every image file in the folder (`*.mask.png` files are ignored automatically), lets you click any image to inspect its live resized preview, and automatically matches filenames against your project's segment IDs (e.g. `s0001.png`, `upscaled_s0002_2x.png`) or segment names (e.g. `Tile 1.png`, `left_cheek.png`). Whenever one or more files match, a **Segment Matches Found** panel pops up with per-file checkboxes and **Batch Replace N Matched Segments** — resizing every checked image to its matched segment's exact `W × H` using your current Aspect & Resampling settings and replacing the entire grid atomically in a single `Ctrl+Z`-undoable step.
3. **Set target dimensions:**
   - **Auto-match selected segment:** Pick any segment in the dropdown (auto-synced with your active selection) or click **Match selected segment** to snap `W × H` to the segment's exact pixel size.
   - **Manual dimensions:** Enter any integer `W` and `H` (`1–16384 px`), optionally toggling **Lock original aspect ratio**.
4. **Adjust framing & quality:**
   - **Aspect-ratio handling:** **Fit** (contain with Transparent, White, or Black letterbox padding), **Fill / Crop** (cover + crop with Center/Top/Bottom/Left/Right alignment), or **Stretch** (exact independent scale).
   - **Resampling:** **Lanczos**, **Bicubic**, **Bilinear**, **Nearest** (crisp pixel art), or **Box**.
   - **Preview controls:** Switch between **Resized Output** and **Original | Resized** side-by-side view, and toggle **Preview segment mask** to see curved clipping boundaries before applying.
5. **Save or replace immediately:**
   - **Save Resized PNG…** saves a lossless RGBA8 PNG (preserving ICC profile) to your chosen folder/filename.
   - **Replace Selected Segment** immediately composites the resized image into the selected segment via the project's non-destructive undo stack — preserving exact coordinates, shape, clipping mask, orientation, z-order, and canvas resolution while leaving every surrounding pixel untouched (`Ctrl+Z` / `Ctrl+Shift+Z` to undo/redo; persists in `.cxproj` / `.cxpz`).

---

## 3.7. Obfuscate / Reverse (Transform & Scramble) Tab

Use the **Obfuscate / Reverse** tab to losslessly flip and scramble an image's RGB channels for unbiased external sketching/painting (e.g., in Krita), then restore the exact original orientation and colors on either the same image or a newly edited external PNG:

1. Click **Obfuscate / Reverse** on the top bar.
2. **Choose input:** Use **Main Canvas** (synced with your open project) or click **Load External Image…** (or drag-and-drop any PNG/JPEG onto the preview canvas) — essential in **Reverse (Restore)** mode when reversing a newly edited PNG from Krita.
3. **Choose direction:** Toggle **Apply (Forward)** to obfuscate, or **Reverse (Restore)** to invert the active recipe. The banner above the preview always shows the exact active recipe and inverse math.
4. **Configure reversible transform:**
   - **Flips:** **Vertical Flip** (checked by default) and/or **Horizontal Flip**.
   - **Color Switching (alpha values preserved untouched, spatially flipped only):**
     - **RGB Channel Permutation (Preset):** `GBR` `(R,G,B)→(G,B,R)` (inverse `BRG`), `BRG`, `GRB`, `RBG`, `BGR`, or `RGB`.
     - **Full Color Randomize (Smooth · White/Black/Grey):** deterministic `SplitMix64` per-channel invert + separated offset shift — remaps white, black, every shade of grey, and all colors into vivid randomized hues while keeping strokes smooth and 100% reversible (live neutral color readout included).
     - **Seeded XOR + Bit-Rotation:** deterministic `SplitMix64` seed or optional custom XOR (`0–255`) + bit-rotation (`0–7`) keys per RGB channel.
     - **Seeded 0–255 Bijective LUT:** deterministic `SplitMix64` per-channel 1-to-1 lookup table.
5. **Save / reload recipes:** Click **Copy Recipe** (`CXOBF1:…`) / **Load Code**, or **Save JSON…** / **Load JSON…** to persist and reload your exact transform recipe later (the last-used recipe is also remembered automatically).
6. **Export or apply:** Click **Export Obfuscated / Restored Lossless PNG…** (native resolution, zero interpolation, ICC preserved) or **Apply to Main Canvas** (100% undoable with `Ctrl+Z` / `Ctrl+Shift+Z`).

---

## 4. Krita Integration (To & From)

### Automatic Krita Discovery
Comix Fix searches for Krita in this order:
1. Environment variable `COMIX_KRITA_PATH` (if set)
2. `B:\apps\Krita\bin\krita.exe` (and `B:\apps\Krita\krita.exe`)
3. `C:\Program Files\Krita (x64)\bin\krita.exe` and `C:\Program Files\Krita*\bin\krita.exe`
4. `%LOCALAPPDATA%\Programs\Krita*\bin\krita.exe`
5. `krita` on system `PATH`

When launching Krita, Comix Fix strips Qt6 environment variables (`QT_QPA_PLATFORM`, `QT_PLUGIN_PATH`, etc.) so Krita's bundled Qt5 starts reliably without DLL or platform-plugin conflicts.

### Live Round-Trip Behavior
- Clicking **Edit in Krita** exports `<output_dir>\<segment_id>.png` (default `B:\Graphics\Krita\comix-edit\s0001.png`) with optional PNG `tEXt` metadata `comix:segment = <project_id>/<segment_id>` and embedded ICC profile.
- **Atomic save watching:** Krita saves PNGs by writing a temporary file and renaming it over the original. Comix Fix watches both the file and its parent directory with a 300 ms debounce, waits for the file to be readable, marks the segment `Edited`, and opens **Replace review** automatically.
- **Non-destructive guardrails:**
  - If you accidentally crop or resize the canvas in Krita, Comix Fix rejects the file with `E_SIZE_MISMATCH` and leaves your image untouched. *(Fix in Krita: `Image → Canvas Size` back to the expected dimensions.)*
  - If Krita strips the `comix:segment` PNG tag, that is allowed — the project manifest is always the source of truth. If the tag is present and belongs to a different segment/project, it is rejected with `E_PROJECT_MISMATCH`.
  - If you paint outside a curved mask's transparent border in Krita, **Replace review** highlights those pixels in yellow (`changed outside mask — will be ignored`) and guarantees they never overwrite the base image.
- **Quick access to saved files:** Click **Output folder** at any time to jump straight to `B:\Graphics\Krita\comix-edit` in Explorer, or **Set output…** to point to another working directory.

### Programmatic & Agentic AI Usage
- **CLI launch with file:** `.\comix-fix.exe path\to\portrait.png` or `.\comix-fix.exe path\to\project.cxproj`
- **Python API (Qt-free):** Import `Engine`, `Codec`, `ProjectStore`, and `DocumentController` directly from `comix_imgedit.core`, `comix_imgedit.io`, and `comix_imgedit.app.document` for headless batch pipelines.
- **MCP Server (for AI agents + Krita MCP):** See [mcp-notes.md](mcp-notes.md) for connecting Antigravity or any MCP client to the headless `comix-fix-mcp` server to orchestrate automated segment cut → Krita MCP edit → pixel-exact reinsert workflows.
