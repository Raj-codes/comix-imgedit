# Manifest Format v1 (`manifest.json`)

Schema: [schema/manifest.v1.schema.json](schema/manifest.v1.schema.json) (JSON Schema Draft 2020-12).

## Project Layout

```text
<name>.cxproj/
  manifest.json            # source of truth (schema_version: 1)
  base.png                 # canonical locked RGBA8 raster (optional in reconstruction bundles)
  pieces/s0001.png         # originally exported native-size piece PNGs
  masks/s0001.mask.png     # authoritative binary 8-bit mask PNG (absent for kind="rect")
  ownership.png            # partition mode only: 16-bit grayscale label map (0 = unowned)
  fog/fog1.mask.png        # optional: per-mask binary 8-bit foreground protection masks
  fog/exports/<id>.mask.png # optional: immutable export protection snapshots for reimport
  blobs/<sha256>.png       # content-addressed replacement & edited-background versions
```

A portable bundle (`.cxpz`) is a ZIP archive of the project directory using forward-slash relative paths. Absolute paths, backslashes, `..` traversal, and symlinks are rejected on import (`E_CORRUPT_FILE`).

## Canonical Coordinate & Hash Rules

- Coordinates: integer canonical pixels, top-left origin, `+x` right, `+y` down, half-open `[x, x+w) × [y, y+h)`.
- Orientation: resolved once at import and recorded in `base.orientation_applied`.
- Coverage rule (`pixel_center_nonzero_topleft_v1`): pixel center `(x+0.5, y+0.5)` inside under nonzero winding with top-left tie-breaking on canonicalized edges.
- Raster hash (`raster_sha256`): SHA-256 of `CXR1 RGBA8 {w}x{h}\n` + C-contiguous straight-alpha bytes (`CXR1 MASK8` for masks, `CXR1 OWN16` little-endian uint16 for ownership maps).
- Optional PNG `tEXt` key `comix:segment` = `<project_id>/<segment_id>`. Rejected on mismatch (`E_PROJECT_MISMATCH`); allowed if stripped by an external editor.

## Schema Compatibility

- Unknown fields on top-level manifest and segment objects (`extra`) are preserved across save/reopen cycles.
- Newer major versions (`schema_version > 1`) are rejected with `E_SCHEMA_VERSION`.
- Saves are atomic (temp file in same directory + `os.replace`).

## Top-Level Fields

| Field | Description |
|---|---|
| `schema_version` | Integer `1`. |
| `project_id` | UUID string identifying the project. |
| `mode` | `"patch"` or `"partition"`. |
| `canvas` | `width`, `height`, `pixel_format` (`RGBA8`), `alpha` (`straight`), `color_space` (`sRGB`), `icc_profile`. |
| `base` | Optional `path`, `raster_sha256`, `source_filename`, `orientation_applied`. Null/absent in base-free reconstruction. |
| `coverage_rule` | `"pixel_center_nonzero_topleft_v1"`. |
| `generator` | Null in patch mode; `{type, seed, params, algorithm_version}` in partition mode. |
| `ownership` | Partition mode only: `{path, id_table}`. |
| `next_segment_seq` | Monotonic integer counter for lowercase IDs (`s0001`, `s0002`, …). |
| `segments` | Array of immutable-placement segment records (`bbox`, `export_rect`, `geometry`, `mask`, `content`, `feather`, `context_margin_px`, `revision`). |
| `fog_mask` | Optional nullable object for Foreground Protection / Fog Masking: `enabled`, `view_mode`, `masks` (independent `Fog 1`, `Fog 2`, … entries), `export_snapshots` (immutable export protection masks), `last_export_id`, `applied_export_id`, `blend_enabled`, `blend_radius_px`, `edited_background` (`ContentRef`), and legacy `mask_path` compatibility. |
