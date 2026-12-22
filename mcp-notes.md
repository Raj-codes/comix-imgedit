# Comix Fix MCP Server — Agentic AI Integration Notes (`mcp-notes.md`)

This document gives any MCP-compatible AI agent everything needed to install, connect to, and optimally operate the headless **Comix Fix MCP server** (`comix-fix-mcp`).

---

## 1. Server Overview

- **Server name:** `comix-fix` (`comix-fix-mcp`)
- **Module:** `src/comix_imgedit/mcp_server.py` (100% Qt-free, headless, fast startup, zero `stdout` logging)
- **Protocol:** Model Context Protocol via official Python `mcp>=2.0` (`MCPServer`), default transport **`stdio`** (optional `--transport streamable-http`)
- **Default output directory:** `B:\Graphics\Krita\comix-edit` (override via `--output-dir`, `COMIX_OUTPUT_DIR`, or the `set_output_dir` tool)
- **Krita auto-detection:** Checks `COMIX_KRITA_PATH` → `B:\apps\Krita\bin\krita.exe` → `C:\Program Files\Krita*` → `%LOCALAPPDATA%\Programs\Krita*` → `PATH`
- **Multi-session state:** Opening an image/project returns a `session_id` and sets it as the active default. Passing `session_id` is optional when working on one image at a time.

---

## 2. Client Connection Config (Copy-Paste)

### Antigravity / Claude Desktop / Cursor / Generic `mcp_config.json` (stdio)

```json
{
  "mcpServers": {
    "comix-fix": {
      "command": "T:\\Projects\\comix-imgedit\\.venv\\Scripts\\python.exe",
      "args": [
        "-m",
        "comix_imgedit.mcp_server"
      ],
      "cwd": "T:\\Projects\\comix-imgedit",
      "env": {
        "COMIX_OUTPUT_DIR": "B:\\Graphics\\Krita\\comix-edit",
        "COMIX_KRITA_PATH": "B:\\apps\\Krita\\bin\\krita.exe"
      }
    }
  }
}
```

### Direct Script Alternative

```json
{
  "mcpServers": {
    "comix-fix": {
      "command": "T:\\Projects\\comix-imgedit\\.venv\\Scripts\\comix-fix-mcp.exe",
      "args": []
    }
  }
}
```

### Streamable HTTP Mode (optional)

```powershell
T:\Projects\comix-imgedit\.venv\Scripts\python.exe -m comix_imgedit.mcp_server --transport streamable-http
```

### Health Check (from shell)

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
T:\Projects\comix-imgedit\.venv\Scripts\python.exe -m pytest tests/unit/test_mcp_server.py -v
```

---

## 3. Tool Reference (25 Tools)

All tools return a structured JSON object with `"ok": true` on success or:
```json
{
  "ok": false,
  "error_code": "E_SIZE_MISMATCH",
  "message": "Human-readable cause and fix",
  "details": {}
}
```

### Session & Configuration
| Tool | Parameters | Returns |
|---|---|---|
| `status` | *(none)* | `server`, `version`, `default_output_dir`, `krita_path`, `active_session_id`, `sessions` |
| `set_output_dir` | `path: str`, `session_id?: str` | `output_dir` (created if absent) |
| `open_image` | `image_path: str`, `project_dir?: str`, `session_id?: str`, `confirm_16bit_downconvert?: bool=false` | `session_id`, `project_id`, `canvas`, `orientation_applied`, `base_sha256`, `composite_sha256`, `notices` |
| `open_project` | `project_path: str` (`.cxproj` dir or `.cxpz` bundle), `session_id?: str` | `session_id`, `mode`, `reconstruction_mode`, `has_base`, `canvas`, `coverage`, `segments` |
| `inspect_session` | `session_id?: str` | `canvas`, `mode`, `composite_sha256`, `can_undo`, `can_redo`, `output_dir`, `roi`, `segments` |
| `save_project` | `dest_path: str`, `as_bundle?: bool=false`, `session_id?: str` | `path`, `is_bundle` |
| `close_session` | `session_id?: str` | `closed_session_id` |

### Segmentation & Layout Generation
| Tool | Parameters | Returns |
|---|---|---|
| `add_rect_segment` | `x: int`, `y: int`, `w: int`, `h: int`, `name?: str`, `context_margin_px?: int=0`, `session_id?: str` | `segment` (`id`, `bbox`, `export_rect`, `area_px`, ...) |
| `add_shape_segment` | `kind: "ellipse"\|"polygon"\|"bezier"\|"freehand"`, `geometry: object`, `name?: str`, `context_margin_px?: int=0`, `session_id?: str` | `segment` with authoritative `pixel_center_nonzero_topleft_v1` binary mask |
| `cut_segment` | `segment_id: str`, `polyline: [[x,y], ...]`, `session_id?: str` | `segments` (two complementary disjoint pieces) |
| `generate_layout` | `layout_type: "grid_rows_cols"\|"grid_tiles"\|"bsp_rects"\|"jigsaw_grid"`, `rows?`, `cols?`, `tile_w?`, `tile_h?`, `merge_remainder?`, `target_pieces?`, `min_size?`, `max_size?`, `seed?`, `tab_ratio?`, `roi?`, `session_id?: str` | `piece_count`, `ownership_sha256`, `generator`, `segments` |

**Geometry schemas for `add_shape_segment`:**
- `ellipse`: `{"cx": 490.0, "cy": 555.0, "rx": 74.0, "ry": 62.0}`
- `polygon` / `freehand`: `{"points": [[x0, y0], [x1, y1], [x2, y2], ...]}` (≥ 3 points)
- `bezier`: `{"commands": [["M", x0, y0], ["C", c1x, c1y, c2x, c2y, x1, y1], ..., ["Z"]]}`

### Export, Validation, Replacement & Reconstruction
| Tool | Parameters | Returns |
|---|---|---|
| `export_piece` | `segment_id: str`, `out_path?: str`, `session_id?: str` | `path`, `width`, `height`, `bbox`, `export_rect`, `raster_sha256`, `state` *(freezes placement)* |
| `export_all_pieces` | `out_dir?: str`, `session_id?: str` | `out_dir`, `file_count`, `files` |
| `preview_replace` | `segment_id: str`, `png_path: str`, `save_diff_heatmap_path?: str`, `confirm_16bit_downconvert?: bool=false`, `session_id?: str` | Non-mutating check: `changed_inside_mask`, `changed_outside_mask`, `width/height`, `bit_depth_ok`, `profile_match`, `warnings`, `diff_heatmap_path` |
| `apply_replace` | `segment_id: str`, `png_path: str`, `feather_radius_px?: int`, `confirm_16bit_downconvert?: bool=false`, `session_id?: str` | `segment`, `changed_inside_mask`, `changed_outside_mask_ignored`, `composite_sha256`, `can_undo` |
| `import_folder_batch` | `folder_path: str`, `dry_run?: bool=false`, `session_id?: str` | `matched`, `unchanged`, `unmatched`, `rejected`, `composite_sha256` |
| `undo_redo` | `action: "undo"\|"redo"`, `session_id?: str` | `applied`, `dirty_rect`, `composite_sha256`, `can_undo`, `can_redo` |
| `export_image` | `out_path?: str`, `session_id?: str` | `path`, `width`, `height`, `raster_sha256` |
| `rebuild_from_pieces` | `out_path?: str`, `allow_incomplete?: bool=false`, `coverage_mask_path?: str`, `session_id?: str` | `is_complete`, `covered_pixels`, `missing_pixels`, `missing_segment_ids`, `rebuilt_sha256`, `out_path`, `coverage_mask_path` |

### Foreground Protection / Fog Masking
| Tool | Parameters | Returns |
|---|---|---|
| `fog_edit_mask` | `operation: "brush"\|"rect"\|"circle"\|"ellipse"\|"cloud"\|"polygon"\|"freehand"\|"morph"\|"auto_segment"\|"clear"`, `geometry?`, `points?`, `radius_px?=24.0`, `erase?=false`, `delta_px?=0`, `sensitivity?=0.5`, `session_id?: str` | `fog` summary (`protected_px`, `coverage_pct`, `fog_visible`, `view_mode`, `blend_enabled`, `has_edited_background`, `can_undo`, `can_redo`) |
| `fog_set_options` | `fog_visible?: bool`, `view_mode?: "fog_preview"\|"export_preview"\|"original"\|"reconstructed"`, `blend_enabled?: bool`, `blend_radius_px?: int`, `session_id?: str` | Updated `fog` state summary |
| `fog_export_masked` | `out_path?: str`, `session_id?: str` | `path`, `width`, `height`, `raster_sha256`, `fog` *(opaque white `(255,255,255,255)` inside mask)* |
| `fog_preview_reimport` | `png_path: str`, `save_diff_heatmap_path?: str`, `confirm_16bit_downconvert?: bool=false`, `session_id?: str` | Non-mutating validation (`width/height`, `changed_background_px`, `changed_protected_px`, `profile_match`, `warnings`) |
| `fog_apply_reimport` | `png_path: str`, `blend_enabled?: bool`, `blend_radius_px?: int`, `confirm_16bit_downconvert?: bool=false`, `session_id?: str` | `changed_background_px`, `changed_protected_px_ignored`, `reconstructed_sha256`, `fog` |
| `fog_export_reconstructed` | `out_path?: str`, `session_id?: str` | `path`, `width`, `height`, `raster_sha256`, `fog` *(original protected foreground + edited background; no white fog)* |

---

## 4. Read-Only MCP Resources

| URI | MIME Type | Content |
|---|---|---|
| `comix://docs/howtouse` | `text/markdown` | End-user & Krita integration guide (`howtouse.md`) |
| `comix://docs/manifest-v1` | `text/markdown` | Manifest format v1 specification (`docs/manifest-v1.md`) |
| `comix://schema/manifest-v1` | `application/json` | JSON Schema Draft 2020-12 (`docs/schema/manifest.v1.schema.json`) |

---

## 5. Optimal Agentic Workflow (Comix Fix MCP + Krita MCP)

When pairing **Comix Fix MCP** with **Krita MCP** to retouch an image without disturbing surrounding pixels:

1. **Open source image:** `comix-fix:open_image(image_path="...")` → record `session_id` and `canvas` dimensions.
2. **Define a realistic segment:** Call `comix-fix:add_rect_segment(...)` or `comix-fix:add_shape_segment(kind="ellipse"|"bezier", ...)` around only the target feature (e.g., eyes, cheek lighting, collar). Use `context_margin_px=16` if Krita needs surrounding visual context while painting.
3. **Export native-size piece:** `comix-fix:export_piece(segment_id="s0001")` → writes `B:\Graphics\Krita\comix-edit\s0001.png` and returns exact `width × height`.
4. **Edit in Krita MCP:**
   - `krita:open_document(path="B:\\Graphics\\Krita\\comix-edit\\s0001.png")`
   - Perform painting/lighting/filter edits in Krita **without changing document width or height**.
   - `krita:export_document(path="B:\\Graphics\\Krita\\comix-edit\\s0001.png")` (or save to a sibling file `s0001_edited.png`).
5. **Validate before applying:** `comix-fix:preview_replace(segment_id="s0001", png_path="...", save_diff_heatmap_path="...")`.
   - Confirm `ok == true`, `changed_inside_mask > 0`, and check `warnings` / `changed_outside_mask`.
6. **Composite non-destructively:** `comix-fix:apply_replace(segment_id="s0001", png_path="...")` (optional `feather_radius_px` in patch mode only; never in partition mode).
7. **Export final lossless PNG:** `comix-fix:export_image()` → writes `B:\Graphics\Krita\comix-edit\<name>_edited.png` with bit-identical outside-mask pixels.
8. **Clean up:** `comix-fix:close_session()` when finished.

---

## 6. Hard Invariants & Error Codes for Agents

- **Coordinates:** Canonical integer pixels, top-left `(0, 0)`, half-open `[x, x+w) × [y, y+h)`.
- **No silent resampling/cropping:** Always preserve exact exported `width × height`. Never rescale an edited piece to force it to fit.
- **Canonical error codes:**
  - `E_SIZE_MISMATCH` — replacement PNG dimensions differ from `export_rect`
  - `E_PROJECT_MISMATCH` — PNG `tEXt` `comix:segment` belongs to another project/segment
  - `E_UNKNOWN_ID` — unknown `session_id` or `segment_id`
  - `E_CORRUPT_FILE` — missing, truncated, or unreadable image/manifest/bundle
  - `E_BIT_DEPTH` — non-exact 16-bit PNG requires explicit `confirm_16bit_downconvert=true`
  - `E_INVALID_GEOMETRY` — zero-area, out-of-bounds, empty mask, or feather requested in partition mode
  - `E_INCOMPLETE_COVERAGE` — base-free rebuild has missing pieces without `allow_incomplete=true`
  - `E_SCHEMA_VERSION` — manifest has unsupported newer major version
