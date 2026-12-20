# Project Status — Comix ImgEdit

**Current phase:** Phase 1 [MVP] complete (`v0.1.0`)
**Next phase:** Phase 2 [V1] — projects, multi-piece, masks/curves, reconstruction (`v0.2.0`)

## Done
- **Phase 0:** Git repo (`main`), public GitHub remote (`Raj-codes/comix-imgedit`), standalone `uv`-managed Python 3.12.16 venv, frozen `contracts.py`, `manifest.v1.schema.json`, `fakes.py`, boundary & contract tests.
- **Phase 1 (`v0.1.0`):**
  - `core/`: `geometry.py`, `hashing.py` (`CXR1` RGBA8/MASK8/OWN16), `compositor.py` (`Engine` implementing `EngineProtocol`, binary replace-in-mask, diff heatmap).
  - `io/`: `codecs.py` (`Codec`, EXIF orientation once, 16-bit PNG via `pypng` exact/non-exact `E_BIT_DEPTH`, ICC & `tEXt` `comix:segment`), `manifest.py` (atomic save, JSON Schema validation, unknown-field preservation, `E_SCHEMA_VERSION`), `store.py` (`ProjectStore`).
  - `app/`: Qt-free `document.py` (`DocumentController`, blob-hash undo/redo stack), `krita.py` (auto-detect, launcher, 300 ms debounced `PieceFileWatcher`).
  - `ui/`: dark-theme 3-region `main_window.py`, mip-pyramid nearest-neighbor `viewport.py` (pan/zoom, pixel grid >= 800%, dirty-rect updates), `inspector.py` (exact integer spinboxes, immutable lock, segment list), `replace_review.py` (A/B `Tab`, Swipe, Diff heatmap, stats).
  - `scripts/`: deterministic `make_fixtures.py` and offscreen `make_screenshots.py` (`<= 300 KB` PNGs).
  - `tests/`: **114 passed, 1 xfailed** (AT-04 curved mask deferred to Phase 2). `ruff check .`: clean.

## Smoke Test Log
- **Phase 1 (automated controller smoke on `test-image/denmark_manga_panel.png`, simulated editor edit):**
  - Rect `(640, 300, 32, 32)` exported, 1-px edit at `(u=11, v=7)` applied, full canvas exported.
  - Diff verified strictly 1 pixel changed at `(x=651, y=307)`.
  - Deliberate 31×32 crop rejected with `E_SIZE_MISMATCH`; composite hash unchanged.
  - Real Krita GUI smoke test: Krita not installed on this machine (auto-skipped honestly; see A3).

## Known Issues
- Krita absent from PATH / standard install dirs (`AT-16` auto-skips honestly).
- Full §6.3 benchmark suite (`scripts/bench.py`) lands in Phase 3 (`AT-15`).
