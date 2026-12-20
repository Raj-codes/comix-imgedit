# Comix ImgEdit

Windows-first, offline desktop app for cutting images into pixel-exact segments, editing pieces in Krita, and reinserting them with zero alignment drift.

![Main window with selection and inspector](docs/screenshots/main_window.png)
![Replace review modal with diff heatmap](docs/screenshots/replace_review.png)

## Quick Start

```powershell
uv venv .venv --managed-python --python 3.12
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
.venv\Scripts\python.exe -m comix_imgedit
```

Run tests and lint:

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\ruff.exe check .
```

## Workflow

1. **Open** a PNG/JPEG (orientation resolved once into canonical straight-alpha RGBA8).
2. **Select** a region on the canvas or type exact integer `x, y, w, h` in the inspector.
3. **Export piece** to a native-size lossless PNG (placement freezes permanently on export).
4. **Edit in Krita** and save — the app detects the save and opens **Replace review** (A/B, Swipe, Diff heatmap).
5. **Apply & Export image** — pixels outside the mask stay bit-identical; undo/redo uses content-addressed blobs.

## Documentation

- Architectural decisions & limitations: [docs/DECISIONS.md](docs/DECISIONS.md)
- Status, benchmarks & smoke test log: [docs/STATUS.md](docs/STATUS.md)
- Manifest JSON Schema v1: [docs/schema/manifest.v1.schema.json](docs/schema/manifest.v1.schema.json)

## Limitations (Phase 1 MVP)

- Assigns ICC profiles rather than converting color spaces; non-sRGB images display accurately only in color-managed viewers.
- No automatic rotation/flip/crop repair by design — Replace review in context is the safeguard.
- External editors may discard RGB under `alpha == 0`; internal round trips enforce strict 4-channel equality.
- JPEG sources are decoded once into `base.png`.
- Large canvases above ~16k×16k are untested. Batch matching (Phase 2) is case-insensitive with lowercase IDs.
