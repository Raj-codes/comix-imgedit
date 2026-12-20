# Architectural & Product Decisions

| ID | Topic | Decision | Rationale / Notes |
|---|---|---|---|
| A1 | GitHub repo visibility | **Override:** `Raj-codes/comix-imgedit`, **public** | User explicitly requested public repo instead of brief default (private). |
| A2 | `test-image/` fixtures | Gitignored; never committed or shown in README | User confirmed. README screenshots use a generated synthetic demo image. |
| A3 | Krita detection | Auto-detect `C:\Program Files\Krita (x64)\bin\krita.exe`, glob `Krita*`, `%LOCALAPPDATA%\Programs\Krita*`, and `PATH` | Auto-skip AT-16 if absent; always report skip honestly. |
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
| D9 | Packaged executable (`comix-fix`) | `comix-fix.spec` builds `dist/comix-fix/comix-fix.exe` (`console=False`) and filters out Conda/PATH `icu*.dll` binaries from `a.binaries`. | PyInstaller otherwise pulled Anaconda's `icuuc.dll`/`icudt73.dll` from `PATH`, shadowing Windows's native `System32\icuuc.dll` required by Qt 6.12 (`WinError 127`). Filtering them fixes real Windows GUI startup and saves ~35 MB. |

## Known Limitations
- MVP assigns ICC profiles rather than converting between color spaces; non-sRGB sources display accurately only in color-managed viewers.
- External editors may crop, resize, trim, flatten, rename, change bit depth, drop alpha, strip metadata, or discard RGB under `alpha == 0`. Comix ImgEdit detects and rejects/flags these; it never silently repairs them.
- No automatic rotation or flip detection, by design. Replace review in context is the safeguard.
- JPEG sources are decoded once into canonical `base.png`; re-decoding the original JPEG with another decoder may differ.
- Memory grows linearly with canvas size; above ~16k×16k is untested.
- Batch ID matching is case-insensitive with lowercase IDs (`s0001`). Watch Windows path lengths on deeply nested directories.
