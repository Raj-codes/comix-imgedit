"""Verify frozen contracts, JSON schema v1, and testing fakes."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import numpy as np
import pytest

from comix_imgedit.contracts import (
    CanonicalRaster,
    CanvasSpec,
    CodecProtocol,
    ComixError,
    EngineProtocol,
    ErrorCode,
    ProjectManifest,
    ProjectStoreProtocol,
    RectI,
    SegmentKind,
    SegmentRecord,
    SegmentState,
)
from comix_imgedit.testing.fakes import FakeCodec, FakeEngine, FakeProjectStore


def test_fakes_satisfy_protocols() -> None:
    assert isinstance(FakeEngine(), EngineProtocol)
    assert isinstance(FakeCodec(), CodecProtocol)
    assert isinstance(FakeProjectStore(), ProjectStoreProtocol)


def test_manifest_schema_accepts_sample_manifest(schema_path: Path) -> None:
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    manifest = ProjectManifest(
        project_id="6f1c2a8e-4b7d-4e0a-9d3f-1b2c3d4e5f60",
        canvas=CanvasSpec(width=1920, height=1080),
        segments=[
            SegmentRecord(
                id="s0001",
                name="patch",
                kind=SegmentKind.RECT,
                state=SegmentState.DRAFT,
                z=1,
                bbox=RectI(640, 300, 32, 32),
                export_rect=RectI(640, 300, 32, 32),
            )
        ],
    )
    validator.validate(manifest.to_dict())


def test_fake_engine_round_trip(tmp_path: Path) -> None:
    engine = FakeEngine()
    base = np.arange(16 * 16 * 4, dtype=np.uint8).reshape((16, 16, 4))
    rect = RectI(4, 3, 5, 6)
    patch = engine.extract_patch(base, rect)
    assert patch.shape == (6, 5, 4)
    out = engine.composite_patch(base, patch, rect)
    assert engine.rasters_equal(base, out, "strict")
    assert engine.raster_sha256(base) == engine.raster_sha256(out)

    with pytest.raises(ComixError) as exc:
        engine.validate_rect(RectI(14, 0, 5, 5), 16, 16)
    assert exc.value.code is ErrorCode.E_INVALID_GEOMETRY

    codec = FakeCodec()
    p = tmp_path / "p.png"
    codec.save_png(patch, p)
    decoded = codec.decode_image(p)
    assert isinstance(decoded, CanonicalRaster)
    assert engine.rasters_equal(decoded.data, patch, "strict")
