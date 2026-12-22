"""Manifest JSON v1 serialization, schema validation, and standalone canonical hashes.

Pure Python + NumPy + jsonschema only: zero Qt or core dependencies.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np

from comix_imgedit.contracts import (
    SCHEMA_VERSION,
    ComixError,
    ErrorCode,
    ProjectManifest,
)

# Fallback inline copy of docs/schema/manifest.v1.schema.json for packaged builds
# where repo docs/ is not beside site-packages.
_EMBEDDED_MANIFEST_V1_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://comix-imgedit.local/schema/manifest.v1.schema.json",
    "title": "Comix ImgEdit Manifest v1",
    "type": "object",
    "additionalProperties": True,
    "required": [
        "schema_version",
        "project_id",
        "mode",
        "canvas",
        "coverage_rule",
        "segments",
    ],
    "properties": {
        "schema_version": {"const": 1},
        "project_id": {"type": "string", "minLength": 1},
        "app": {
            "type": "object",
            "additionalProperties": True,
            "properties": {
                "name": {"type": "string"},
                "version": {"type": "string"},
            },
        },
        "mode": {"enum": ["patch", "partition"]},
        "canvas": {
            "type": "object",
            "additionalProperties": True,
            "required": ["width", "height", "pixel_format", "alpha", "color_space"],
            "properties": {
                "width": {"type": "integer", "minimum": 1},
                "height": {"type": "integer", "minimum": 1},
                "pixel_format": {"enum": ["RGBA8", "RGBA16"]},
                "alpha": {"const": "straight"},
                "color_space": {"type": "string", "minLength": 1},
                "icc_profile": {
                    "type": "object",
                    "additionalProperties": True,
                    "properties": {
                        "embedded": {"type": "boolean"},
                        "path": {
                            "type": ["string", "null"],
                            "pattern": "^(?!/)(?![A-Za-z]:)[^\\\\]*$",
                        },
                        "sha256": {"type": ["string", "null"]},
                    },
                },
            },
        },
        "base": {
            "type": ["object", "null"],
            "additionalProperties": True,
            "properties": {
                "path": {"$ref": "#/$defs/relPathOrNull"},
                "raster_sha256": {"type": ["string", "null"]},
                "source_filename": {"type": ["string", "null"]},
                "orientation_applied": {"type": "integer", "minimum": 1, "maximum": 8},
            },
        },
        "coverage_rule": {"type": "string", "minLength": 1},
        "generator": {
            "type": ["object", "null"],
            "additionalProperties": True,
            "required": ["type", "seed", "params", "algorithm_version"],
            "properties": {
                "type": {"type": "string"},
                "seed": {"type": "integer"},
                "params": {"type": "object"},
                "algorithm_version": {"type": "string"},
            },
        },
        "ownership": {
            "type": "object",
            "additionalProperties": True,
            "required": ["path", "id_table"],
            "properties": {
                "path": {"$ref": "#/$defs/relPath"},
                "id_table": {
                    "type": "object",
                    "additionalProperties": {"type": "string", "pattern": "^s[0-9]{4,}$"},
                },
            },
        },
        "fog_mask": {
            "type": ["object", "null"],
            "additionalProperties": True,
            "properties": {
                "enabled": {"type": "boolean"},
                "mask_path": {"$ref": "#/$defs/relPathOrNull"},
                "mask_sha256": {"type": ["string", "null"]},
                "area_px": {"type": "integer", "minimum": 0},
                "edited_background": {
                    "oneOf": [{"type": "null"}, {"$ref": "#/$defs/contentRef"}]
                },
                "blend_enabled": {"type": "boolean"},
                "blend_radius_px": {"type": "integer", "minimum": 0},
                "view_mode": {
                    "enum": ["fog_preview", "export_preview", "original", "reconstructed"]
                },
                "operations": {"type": "array", "items": {"type": "object"}},
            },
        },
        "next_segment_seq": {"type": "integer", "minimum": 1},
        "segments": {
            "type": "array",
            "items": {"$ref": "#/$defs/segment"},
        },
    },
    "$defs": {
        "relPath": {
            "type": "string",
            "minLength": 1,
            "pattern": "^(?!/)(?![A-Za-z]:)[^\\\\]+$",
        },
        "relPathOrNull": {
            "oneOf": [
                {"type": "null"},
                {"$ref": "#/$defs/relPath"},
            ]
        },
        "rectI": {
            "type": "object",
            "additionalProperties": False,
            "required": ["x", "y", "w", "h"],
            "properties": {
                "x": {"type": "integer", "minimum": 0},
                "y": {"type": "integer", "minimum": 0},
                "w": {"type": "integer", "minimum": 1},
                "h": {"type": "integer", "minimum": 1},
            },
        },
        "contentRef": {
            "type": "object",
            "additionalProperties": True,
            "required": ["path", "raster_sha256"],
            "properties": {
                "path": {"$ref": "#/$defs/relPath"},
                "raster_sha256": {"type": "string", "minLength": 1},
                "imported_from": {"type": ["string", "null"]},
                "imported_at": {"type": ["string", "null"]},
            },
        },
        "segment": {
            "type": "object",
            "additionalProperties": True,
            "required": ["id", "name", "kind", "state", "z", "bbox", "export_rect", "mask"],
            "properties": {
                "id": {"type": "string", "pattern": "^s[0-9]{4,}$"},
                "name": {"type": "string"},
                "kind": {
                    "enum": ["rect", "ellipse", "polygon", "bezier", "freehand", "partition"]
                },
                "state": {
                    "enum": ["draft", "exported", "edited", "replaced", "missing", "rejected"]
                },
                "z": {"type": "integer"},
                "bbox": {"$ref": "#/$defs/rectI"},
                "export_rect": {"$ref": "#/$defs/rectI"},
                "geometry": {"type": ["object", "null"]},
                "mask": {
                    "type": "object",
                    "additionalProperties": True,
                    "required": ["encoding"],
                    "properties": {
                        "encoding": {"enum": ["full_rect", "png_gray8_binary"]},
                        "path": {"$ref": "#/$defs/relPathOrNull"},
                        "coverage_rule": {"type": "string"},
                        "area_px": {"type": "integer", "minimum": 0},
                        "raster_sha256": {"type": ["string", "null"]},
                    },
                },
                "content": {
                    "type": "object",
                    "additionalProperties": True,
                    "properties": {
                        "original": {
                            "oneOf": [{"type": "null"}, {"$ref": "#/$defs/contentRef"}]
                        },
                        "current": {
                            "oneOf": [{"type": "null"}, {"$ref": "#/$defs/contentRef"}]
                        },
                    },
                },
                "feather": {
                    "type": "object",
                    "additionalProperties": True,
                    "properties": {
                        "enabled": {"type": "boolean"},
                        "radius_px": {"type": "integer", "minimum": 0},
                    },
                },
                "context_margin_px": {"type": "integer", "minimum": 0},
                "revision": {"type": "integer", "minimum": 0},
            },
        },
    },
}


def canonical_raster_sha256(arr: np.ndarray) -> str:
    """Compute canonical `CXR1 RGBA8 {w}x{h}\\n` SHA-256 digest without importing `core`."""
    if arr.ndim != 3 or arr.shape[2] != 4 or arr.dtype != np.uint8:
        raise ValueError(
            "canonical_raster_sha256 expects (H, W, 4) uint8, "
            f"got shape={arr.shape}, dtype={arr.dtype}"
        )
    contig = np.ascontiguousarray(arr, dtype=np.uint8)
    h, w = contig.shape[:2]
    header = f"CXR1 RGBA8 {w}x{h}\n".encode("ascii")
    hasher = hashlib.sha256()
    hasher.update(header)
    hasher.update(contig.tobytes(order="C"))
    return hasher.hexdigest()


def canonical_mask_sha256(arr: np.ndarray) -> str:
    """Compute canonical `CXR1 MASK8 {w}x{h}\\n` SHA-256 digest without importing `core`."""
    if arr.ndim != 2 or arr.dtype != np.uint8:
        raise ValueError(
            f"canonical_mask_sha256 expects (H, W) uint8, got shape={arr.shape}, dtype={arr.dtype}"
        )
    contig = np.ascontiguousarray(arr, dtype=np.uint8)
    h, w = contig.shape[:2]
    header = f"CXR1 MASK8 {w}x{h}\n".encode("ascii")
    hasher = hashlib.sha256()
    hasher.update(header)
    hasher.update(contig.tobytes(order="C"))
    return hasher.hexdigest()


def _resolve_schema_path() -> Path | None:
    candidates: list[Path] = []
    # Repo tree relative to src/comix_imgedit/io/manifest.py -> parents[3]
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "docs" / "schema" / "manifest.v1.schema.json"
        if candidate.is_file():
            candidates.append(candidate)
            break
    # PyInstaller _MEIPASS support
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        mp_candidate = Path(meipass) / "docs" / "schema" / "manifest.v1.schema.json"
        if mp_candidate.is_file():
            candidates.append(mp_candidate)
    return candidates[0] if candidates else None


@lru_cache(maxsize=1)
def _get_manifest_validator() -> jsonschema.Draft202012Validator:
    schema_path = _resolve_schema_path()
    if schema_path is not None:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
    else:
        schema = _EMBEDDED_MANIFEST_V1_SCHEMA
    return jsonschema.Draft202012Validator(schema)


def _check_schema_version_field(data: Any, source_desc: str) -> None:
    if not isinstance(data, dict):
        raise ComixError(
            ErrorCode.E_CORRUPT_FILE,
            f"Manifest in {source_desc} must be a JSON object.",
        )
    if "schema_version" not in data:
        raise ComixError(
            ErrorCode.E_CORRUPT_FILE,
            f"Manifest in {source_desc} is missing required 'schema_version'.",
        )
    sv = data["schema_version"]
    if isinstance(sv, bool) or not isinstance(sv, int):
        raise ComixError(
            ErrorCode.E_SCHEMA_VERSION,
            f"Invalid manifest schema_version {sv!r} in {source_desc}; "
            f"expected integer {SCHEMA_VERSION}.",
        )
    if sv > SCHEMA_VERSION:
        raise ComixError(
            ErrorCode.E_SCHEMA_VERSION,
            f"Manifest schema_version {sv} in {source_desc} is newer than "
            f"supported major version {SCHEMA_VERSION}.",
            details={"schema_version": sv, "supported": SCHEMA_VERSION},
        )
    if sv != SCHEMA_VERSION:
        raise ComixError(
            ErrorCode.E_SCHEMA_VERSION,
            f"Unsupported manifest schema_version {sv} in {source_desc}; "
            f"expected {SCHEMA_VERSION}.",
            details={"schema_version": sv, "supported": SCHEMA_VERSION},
        )


def _validate_manifest_dict(data: dict[str, Any], source_desc: str) -> None:
    _check_schema_version_field(data, source_desc)
    validator = _get_manifest_validator()
    errors = sorted(validator.iter_errors(data), key=lambda e: list(e.absolute_path))
    if errors:
        first = errors[0]
        loc = ".".join(str(p) for p in first.absolute_path) or "<root>"
        if list(first.absolute_path) == ["schema_version"]:
            raise ComixError(
                ErrorCode.E_SCHEMA_VERSION,
                f"Manifest schema_version invalid at {loc} in {source_desc}: {first.message}",
            )
        raise ComixError(
            ErrorCode.E_CORRUPT_FILE,
            f"Manifest validation failed at {loc} in {source_desc}: {first.message}",
        )


def save_manifest(manifest: ProjectManifest, path: Path) -> None:
    """Validate against `manifest.v1.schema.json` and atomically write UTF-8 JSON."""
    path = Path(path)
    payload = manifest.to_dict()
    _validate_manifest_dict(payload, str(path))

    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    raw = serialized.encode("utf-8")

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def load_manifest(path: Path) -> ProjectManifest:
    """Read, validate, and deserialize a `ProjectManifest` from JSON."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ComixError(
            ErrorCode.E_CORRUPT_FILE,
            f"Cannot read manifest file {path}: {exc}",
        ) from exc

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ComixError(
            ErrorCode.E_CORRUPT_FILE,
            f"Corrupt JSON in manifest {path}: {exc}",
        ) from exc

    _validate_manifest_dict(data, str(path))

    try:
        return ProjectManifest.from_dict(data)
    except Exception as exc:
        raise ComixError(
            ErrorCode.E_CORRUPT_FILE,
            f"Failed to parse manifest structure in {path}: {exc}",
        ) from exc
