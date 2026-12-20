# Project Status — Comix ImgEdit

**Current phase:** Phase 2 [V1] complete (`v0.2.0`)
**Next phase:** Phase 3 [V1] — generators, constraints, feather/margin, perf & PyInstaller (`v0.3.0`)

## Done
- **Phase 0:** Git repo (`main`), public GitHub remote (`Raj-codes/comix-imgedit`), standalone `uv`-managed Python 3.12.16 venv, frozen `contracts.py`, `manifest.v1.schema.json`, `fakes.py`, boundary & contract tests.
- **Phase 1 (`v0.1.0`):** Exact rect patch round-trip, `core/{geometry,hashing,compositor}.py`, `io/{codecs,manifest,store}.py`, `app/{document,krita}.py`, dark-theme PySide6 UI (`viewport`, `inspector`, `replace_review`, `main_window`), fixtures, offscreen screenshots.
- **Phase 2 (`v0.2.0`):**
  - `core/`: `rasterizer.py` (deterministic de Casteljau + canonicalized top-left nonzero scanline + pixel-center ellipse), `masks.py` (complementary Cut splitting), `ownership.py` (16-bit ownership map + base-free reconstruction + `CoverageReport`).
  - `io/`: `bundle.py` (`.cxpz` zip w/ zip-slip rejection + 16-bit grayscale `ownership.png` via `pypng`), `batch.py` (case-insensitive stem ID matching, batch export), extended `store.py` (base-free `load_project`).
  - `app/` & `ui/`: `Ellipse (E)`, `Polygon (P)`, `Bézier (B)`, `Freehand (L)`, `Cut (C)`, z-order, all 6 status chips, `BatchSummaryDialog`, `ReconstructionDialog` (`Allow incomplete` gate), `.cxproj`/`.cxpz`/batch toolbar.
  - `docs/manifest-v1.md` and 4 crisp screenshots (`<= 300 KB` each).
  - `tests/`: **AT-01..AT-07, AT-09..AT-13** green (`0` xfails; `AT-16` honestly skipped because Krita is absent). `ruff check .`: clean.

## Smoke Test Log
- **Phase 1:** `(640, 300, 32, 32)` on `denmark_manga_panel.png`, 1-px edit landed strictly at `(651, 307)`; 31×32 crop rejected with `E_SIZE_MISMATCH`.
- **Phase 2:** Bézier cheek mask (`area=17,144 px`) saved to `.cxproj` on `denmark_manga_panel.png`, deleted `base.png`, reloaded (`base=None`), verified `E_INCOMPLETE_COVERAGE` raised cleanly without `allow_incomplete`.

## Known Issues
- Krita absent from PATH / standard install dirs (`AT-16` auto-skips honestly).
- Segment list card text slightly clips `"Locked"` badge on narrow widths (queued for Phase 3 polish).
- Benchmarks (`scripts/bench.py`, `AT-15`) and PyInstaller spec land in Phase 3.
