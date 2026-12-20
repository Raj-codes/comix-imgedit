"""Unit tests for manifest schema validation, unknown-field preservation, and ProjectStore."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import ImageCms

from comix_imgedit.contracts import (
    PNG_TEXT_KEY,
    BaseSpec,
    CanonicalRaster,
    CanvasSpec,
    ComixError,
    ContentRef,
    ErrorCode,
    ProjectManifest,
    ProjectStoreProtocol,
    RectI,
    SegmentContent,
    SegmentKind,
    SegmentRecord,
    SegmentState,
)
from comix_imgedit.io import (
    Codec,
    ProjectStore,
    canonical_mask_sha256,
    canonical_raster_sha256,
    check_segment_metadata,
    load_manifest,
    save_manifest,
)


def _sample_manifest() -> ProjectManifest:
    return ProjectManifest(
        project_id="11111111-2222-4333-8444-555555555555",
        canvas=CanvasSpec(width=640, height=480),
        base=BaseSpec(
            path="base.png",
            raster_sha256="a" * 64,
            source_filename="panel.png",
            orientation_applied=1,
        ),
        segments=[
            SegmentRecord(
                id="s0001",
                name="Speech bubble",
                kind=SegmentKind.RECT,
                state=SegmentState.EXPORTED,
                z=1,
                bbox=RectI(10, 20, 32, 24),
                export_rect=RectI(10, 20, 32, 24),
                content=SegmentContent(
                    original=ContentRef(path="pieces/s0001.png", raster_sha256="b" * 64),
                    current=None,
                ),
                extra={"future_seg_flag": True, "custom_tag": "bubble-v2"},
            )
        ],
        extra={"future_top_level": {"note": "forward-compatible"}},
    )


def test_canonical_hashes_match_cxr1_spec() -> None:
    import hashlib

    rgba = np.arange(3 * 4 * 4, dtype=np.uint8).reshape((3, 4, 4))
    expected_rgba = hashlib.sha256(b"CXR1 RGBA8 4x3\n" + rgba.tobytes(order="C")).hexdigest()
    assert canonical_raster_sha256(rgba) == expected_rgba

    # Non-contiguous slice produces identical hash
    padded = np.zeros((10, 10, 4), dtype=np.uint8)
    padded[2:5, 3:7] = rgba
    sub = padded[2:5, 3:7]
    assert not sub.flags["C_CONTIGUOUS"]
    assert canonical_raster_sha256(sub) == expected_rgba

    mask = np.array([[0, 255, 255], [255, 0, 255]], dtype=np.uint8)
    expected_mask = hashlib.sha256(b"CXR1 MASK8 3x2\n" + mask.tobytes(order="C")).hexdigest()
    assert canonical_mask_sha256(mask) == expected_mask


def test_manifest_round_trip_preserves_unknown_fields(tmp_path: Path) -> None:
    manifest = _sample_manifest()
    mpath = tmp_path / "manifest.json"
    save_manifest(manifest, mpath)

    loaded = load_manifest(mpath)
    assert loaded.project_id == manifest.project_id
    assert loaded.extra == {"future_top_level": {"note": "forward-compatible"}}
    assert len(loaded.segments) == 1
    assert loaded.segments[0].extra == {"future_seg_flag": True, "custom_tag": "bubble-v2"}

    # Re-saving keeps unknown fields intact in JSON on disk
    mpath2 = tmp_path / "manifest2.json"
    save_manifest(loaded, mpath2)
    raw_json = json.loads(mpath2.read_text(encoding="utf-8"))
    assert raw_json["future_top_level"] == {"note": "forward-compatible"}
    assert raw_json["segments"][0]["custom_tag"] == "bubble-v2"


def test_manifest_rejects_newer_schema_version_with_e_schema_version(tmp_path: Path) -> None:
    manifest = _sample_manifest()
    payload = manifest.to_dict()
    payload["schema_version"] = 2

    mpath = tmp_path / "manifest_v2.json"
    mpath.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ComixError) as exc_info:
        load_manifest(mpath)
    assert exc_info.value.code is ErrorCode.E_SCHEMA_VERSION


def test_manifest_rejects_corrupt_json_and_backslash_or_absolute_paths(tmp_path: Path) -> None:
    # Corrupt JSON
    bad_json = tmp_path / "corrupt.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ComixError) as exc_corrupt:
        load_manifest(bad_json)
    assert exc_corrupt.value.code is ErrorCode.E_CORRUPT_FILE

    # Windows backslash path rejected by schema
    m_backslash = _sample_manifest()
    m_backslash.segments[0].content.original = ContentRef(
        path="pieces\\s0001.png",
        raster_sha256="c" * 64,
    )
    with pytest.raises(ComixError) as exc_bs:
        save_manifest(m_backslash, tmp_path / "bs.json")
    assert exc_bs.value.code is ErrorCode.E_CORRUPT_FILE

    # Leading slash path rejected by schema
    m_abs = _sample_manifest()
    m_abs.base = BaseSpec(path="/abs/base.png", raster_sha256="a" * 64)
    with pytest.raises(ComixError) as exc_abs:
        save_manifest(m_abs, tmp_path / "abs.json")
    assert exc_abs.value.code is ErrorCode.E_CORRUPT_FILE

    # Drive-letter path rejected by schema
    m_drive = _sample_manifest()
    m_drive.base = BaseSpec(path="C:/proj/base.png", raster_sha256="a" * 64)
    with pytest.raises(ComixError) as exc_drive:
        save_manifest(m_drive, tmp_path / "drive.json")
    assert exc_drive.value.code is ErrorCode.E_CORRUPT_FILE


def test_project_store_protocol_and_lifecycle(tmp_path: Path) -> None:
    store = ProjectStore()
    assert isinstance(store, ProjectStoreProtocol)

    icc_bytes = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    base_data = np.zeros((32, 48, 4), dtype=np.uint8)
    base_data[..., 0] = 120
    base_data[..., 1] = 80
    base_data[..., 2] = 200
    base_data[..., 3] = 255
    base_data[0, 0] = (15, 25, 35, 0)  # transparent pixel with nonzero RGB

    base_raster = CanonicalRaster(
        data=base_data,
        icc_profile=icc_bytes,
        orientation_applied=6,
    )

    proj_dir = tmp_path / "demo.comix"
    manifest = store.init_project(proj_dir, base_raster, source_filename="page01.jpg")

    assert (proj_dir / "pieces").is_dir()
    assert (proj_dir / "masks").is_dir()
    assert (proj_dir / "blobs").is_dir()
    assert (proj_dir / "base.png").is_file()
    assert (proj_dir / "manifest.json").is_file()
    assert (proj_dir / "profile.icc").is_file()

    assert manifest.canvas.width == 48
    assert manifest.canvas.height == 32
    assert manifest.canvas.icc_profile.embedded is True
    assert manifest.base is not None
    assert manifest.base.source_filename == "page01.jpg"
    assert manifest.base.orientation_applied == 6

    decoded_base = store.load_blob(proj_dir, "base.png")
    assert np.array_equal(decoded_base.data, base_data)
    assert decoded_base.icc_profile == icc_bytes

    # Add segment and save piece + mask
    seg_id = manifest.allocate_segment_id()
    rect = RectI(4, 6, 12, 10)
    seg = SegmentRecord(
        id=seg_id,
        name="Patch 1",
        kind=SegmentKind.POLYGON,
        state=SegmentState.EXPORTED,
        z=1,
        bbox=rect,
        export_rect=rect,
    )
    manifest.segments.append(seg)

    patch = base_data[rect.y : rect.y2, rect.x : rect.x2].copy()
    mask = np.zeros((rect.h, rect.w), dtype=np.uint8)
    mask[1:9, 2:10] = 255

    piece_path = store.save_piece(proj_dir, manifest, seg, patch, mask=mask)
    assert piece_path == proj_dir / "pieces" / "s0001.png"
    assert piece_path.is_file()
    assert (proj_dir / "masks" / "s0001.mask.png").is_file()

    assert seg.content.original is not None
    assert seg.content.original.path == "pieces/s0001.png"
    assert seg.content.original.raster_sha256 == canonical_raster_sha256(patch)

    assert seg.mask.encoding == "png_gray8_binary"
    assert seg.mask.path == "masks/s0001.mask.png"
    assert seg.mask.area_px == int(np.count_nonzero(mask > 0))
    assert seg.mask.raster_sha256 == canonical_mask_sha256(mask)

    # Verify piece PNG carries tEXt comix:segment and ICC profile
    codec = Codec()
    decoded_piece = codec.decode_image(piece_path)
    assert np.array_equal(decoded_piece.data, patch)
    assert decoded_piece.icc_profile == icc_bytes
    assert decoded_piece.text_metadata.get(PNG_TEXT_KEY) == f"{manifest.project_id}/s0001"
    check_segment_metadata(decoded_piece, manifest.project_id, "s0001")

    # Content-addressed store_blob is idempotent and loadable via load_blob
    edited_patch = patch.copy()
    edited_patch[3, 3] = (255, 0, 128, 255)
    blob_sha = canonical_raster_sha256(edited_patch)

    blob_path1 = store.store_blob(proj_dir, edited_patch, blob_sha, icc_profile=icc_bytes)
    assert blob_path1 == proj_dir / "blobs" / f"{blob_sha}.png"
    mtime1 = blob_path1.stat().st_mtime_ns

    # Second call with same hash skips overwriting
    blob_path2 = store.store_blob(proj_dir, edited_patch, blob_sha, icc_profile=icc_bytes)
    assert blob_path2 == blob_path1
    assert blob_path2.stat().st_mtime_ns == mtime1

    loaded_blob = store.load_blob(proj_dir, f"blobs/{blob_sha}.png")
    assert np.array_equal(loaded_blob.data, edited_patch)
    assert loaded_blob.icc_profile == icc_bytes

    # Save & reload manifest with updated segment
    seg.content.current = ContentRef(
        path=f"blobs/{blob_sha}.png",
        raster_sha256=blob_sha,
        imported_from="s0001_edited.png",
    )
    seg.state = SegmentState.REPLACED
    store.save_manifest(proj_dir, manifest)

    reloaded = store.load_manifest(proj_dir)
    reloaded_seg = reloaded.get_segment("s0001")
    assert reloaded_seg is not None
    assert reloaded_seg.state is SegmentState.REPLACED
    assert reloaded_seg.content.current is not None
    assert reloaded_seg.content.current.raster_sha256 == blob_sha
