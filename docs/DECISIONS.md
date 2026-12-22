# Architectural & Product Decisions

| ID | Topic | Decision | Rationale / Notes |
|---|---|---|---|
| A1 | GitHub repo visibility | **Override:** `Raj-codes/comix-imgedit`, **public** | User explicitly requested public repo instead of brief default (private). |
| A2 | `test-image/` fixtures | Raw `test-image/` directory stays gitignored; **updated per user request:** README screenshots showcase realistic portrait retouching on `image_6139b41b.png` (with synthetic fallback if absent). | User explicitly requested showcasing realistic segments on `image_6139b41b.png`. |
| A3 | Krita detection | Auto-detect `COMIX_KRITA_PATH`, `B:\apps\Krita\bin\krita.exe`, `C:\Program Files\Krita (x64)\bin\krita.exe`, glob `Krita*`, `%LOCALAPPDATA%\Programs\Krita*`, and `PATH`; strip Qt6/offscreen env vars on launch. | Confirmed live at `B:\apps\Krita\bin\krita.exe`; `AT-16` runs and passes cleanly. |
| A4 | Grid remainder rule | `base = W // cols`, `r = W % cols`; first `r` columns get `base + 1` (same for rows) | Example: 1000 px / 3 = 334, 333, 333. Deterministic, zero gaps. |
| A5 | Tile grid remainder | Last row/column get partial tiles; optional merge into previous tile | Preserves exact tile dimensions elsewhere. |
| A6 | Deterministic PRNG | Pure-Python `SplitMix64` with explicit 64-bit masking + unbiased `randint` | Independent of Python/NumPy RNG version changes. |
| A7 | Context margin | Opt-in, default `0` px (Phase 3) | Outer context exported for editing; inner mask composited exclusively. |
| A8 | Desktop stack | Python 3.12 + PySide6 (Qt 6 Widgets) + NumPy + Pillow + `pypng` + `jsonschema` | Simple, auditable CPU raster math; exact integer slicing; fast QPainter viewport; offscreen screenshot support. |
| D1 | Mouse-to-canonical snapping | Inverse view transform; `floor` for point picking / single clicks; nearest-integer `round` for drag edges, clamped to `[0, W]` / `[0, H]` | Keeps zoom-independent integer coordinates (AT-11). |
| D2 | Bézier flattening | Recursive de Casteljau subdivision, `flatness_tol = 0.1` px, `max_depth = 12` | Deterministic across platforms and Python versions. |
| D3 | Vector coverage rule | `pixel_center_nonzero_topleft_v1`: canonicalized unordered edges (`y_lo < y_hi`), scanline `y_lo <= y+0.5 < y_hi`, winding via `x+0.5 < x_int` | Shared edges between adjacent pieces yield exact complementary masks (`sum == 1`, zero seams). Never use `PIL.ImageDraw.polygon` for authoritative masks. |
| D4 | 16-bit PNG handling | Inspect PNG IHDR before Pillow decode; decode 16-bit via `pypng`. Exact `v % 257 == 0` downconverts losslessly; otherwise raises `E_BIT_DEPTH` unless user confirms `round(v * 255 / 65535)`. | Prevents silent Pillow truncation. |
| D5 | Canonical raster hash | SHA-256 of `CXR1 RGBA8 {w}x{h}\n` + C-contiguous straight-alpha bytes (`MASK8` for masks, `OWN16` for ownership maps). | Pixel identity checked on decoded rasters, never file bytes. |
| D6 | External editor equality | Strict 4-channel equality internally; transparent-normalized equality only for external-editor round trips (Krita may discard RGB under `alpha == 0`). | Mode is always reported explicitly. |
| D7 | Default Git branch | `main` (`git init -b main`, overriding local `master` default). | Matches brief conventions. |
| D8 | Standalone Python runtime | `uv`-managed CPython 3.12.16 (`--managed-python`) instead of Anaconda base. | Anaconda's `msvcp140.dll` (`14.44.35208.0`) collided with PySide6 6.12.1 (`14.44.35211.0`, `WinError 127`). Standalone Python also keeps PyInstaller clean and runs inside the sandbox. |
| D9 | Packaged executable (`comix-fix`) | `comix-fix.spec` builds a single-file `comix-fix.exe` (`console=False`, copied into repo root, gitignored) and filters out Conda/PATH `icu*.dll` binaries from `a.binaries`. | PyInstaller otherwise pulled Anaconda's `icuuc.dll`/`icudt73.dll` from `PATH`, shadowing Windows's native `System32\icuuc.dll` required by Qt 6.12 (`WinError 127`). Filtering them fixes real Windows GUI startup and saves ~35 MB. |
| D10 | Application icon | Generated `assets/comix-fix.ico` (16–256 px) + `assets/comix-fix.png` via `scripts/make_icon.py`; embedded in `comix-fix.exe` and set via `window.setWindowIcon`. | Unique comic-panel + detached pixel-registration patch icon. |
| D11 | Output folder default & persistence | Default `B:\Graphics\Krita\comix-edit`, persisted via `QSettings("ComixFix", "ComixImgEdit")`; toolbar provides **Output folder** (opens File Explorer) and **Set output…** (changes folder). | Keeps exported pieces and composite PNGs organized alongside Krita graphics work; falls back to `~/Pictures/comix-edit` only if `B:\` is unavailable. |
| D12 | Foreground Protection / Fog Masking | Optional `fog_mask` block in `manifest.v1` + native-res `fog/protection.mask.png` + content-addressed `blobs/<sha256>.png` edited background. Opaque white `(255,255,255,255)` export; exact integer replacement default; opt-in interior boundary blend; offline border-contrast/alpha auto-mask heuristic. | Preserves existing segmentation & reconstruction workflows and schema v1 compatibility; zero cloud/model downloads required; white export fog is strictly a visualization/export transform and never baked into reconstructed output. |
| D13 | Segment Resizer tab | Dedicated Qt-free `core/resizer.py` (`Fit`, `Fill/Crop`, `Stretch`; `Lanczos`/`Bicubic`/`Bilinear`/`Nearest`/`Box`, premultiplied `RGBa` resampling for transparent sources, exact identity short-circuit) + `ui/segment_resizer.py` integrated via `DocumentController.apply_replace`. | Reuses existing blob-backed undo stack, clipping masks, z-order, and `.cxproj`/`.cxpz` persistence with zero schema changes and zero risk of altering surrounding pixels or canvas dimensions. |

## Known Limitations
- MVP assigns ICC profiles rather than converting between color spaces; non-sRGB sources display accurately only in color-managed viewers.
- External editors may crop, resize, trim, flatten, rename, change bit depth, drop alpha, strip metadata, or discard RGB under `alpha == 0`. Comix ImgEdit detects and rejects/flags these; it never silently repairs them.
- No automatic rotation or flip detection, by design. Replace review in context is the safeguard.
- JPEG sources are decoded once into canonical `base.png`; re-decoding the original JPEG with another decoder may differ.
- Memory grows linearly with canvas size; above ~16k×16k is untested.
- Batch ID matching is case-insensitive with lowercase IDs (`s0001`). Watch Windows path lengths on deeply nested directories.
