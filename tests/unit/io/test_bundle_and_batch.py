"""Unit tests for .cxpz bundles, 16-bit ownership PNGs, batch stem matching/import/export,
and ProjectStore full save/reopen (including without base.png).
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import png
import pytest

from comix_imgedit.contracts import (
    PNG_TEXT_KEY,
    CanonicalRaster,
    ComixError,
    ContentRef,
    ErrorCode,
    RectI,
    SegmentKind,
    SegmentRecord,
    SegmentState,
)
from comix_imgedit.io import (
    Codec,
    ProjectStore,
    canonical_raster_sha256,
    export_batch_pieces,
    export_bundle,
    extract_segment_id_from_stem,
    import_bundle,
    load_ownership_png,
    match_batch_import_folder,
    save_ownership_png,
    save_png,
)


def _make_rgba(w: int, h: int, seed_offset: int = 0) -> np.ndarray:
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    alphas = (0, 1, 127, 254, 255)
    for y in range(h):
        for x in range(w):
            arr[y, x, 0] = ((x * 19 + y * 7 + 13 + seed_offset) % 254) + 1
            arr[y, x, 1] = ((x * 11 + y * 23 + 29 + seed_offset) % 254) + 1
            arr[y, x, 2] = (((x ^ y) * 17 + 5 + seed_offset) % 254) + 1
            arr[y, x, 3] = alphas[(y * w + x + seed_offset) % len(alphas)]
    return arr


def test_ownership_16bit_png_exact_lossless_round_trip(tmp_path: Path) -> None:
    values = [0, 1, 255, 256, 4096, 65535]
    ownership = np.array(
        [
            [values[0], values[1], values[2]],
            [values[3], values[4], values[5]],
        ],
        dtype=np.uint16,
    )
    out = tmp_path / "ownership.png"
    save_ownership_png(ownership, out)

    # Confirm PNG on disk is genuinely 16-bit grayscale (color_type=0, bit_depth=16)
    reader = png.Reader(filename=str(out))
    w, h, _, info = reader.read()
    assert (w, h) == (3, 2)
    assert info["bitdepth"] == 16
    assert info["greyscale"] is True
    assert info["alpha"] is False

    loaded = load_ownership_png(out)
    assert loaded.dtype == np.uint16
    assert loaded.shape == (2, 3)
    assert loaded.flags["C_CONTIGUOUS"]
    assert np.array_equal(loaded, ownership)
    for idx, expected in enumerate(values):
        assert int(loaded.flat[idx]) == expected

    # Reject 8-bit PNG when loading ownership
    bad8 = tmp_path / "bad8.png"
    save_png(_make_rgba(3, 2), bad8)
    with pytest.raises(ComixError) as exc_bad:
        load_ownership_png(bad8)
    assert exc_bad.value.code is ErrorCode.E_CORRUPT_FILE


def test_bundle_cxpz_export_import_round_trip_and_zip_slip_rejection(tmp_path: Path) -> None:
    store = ProjectStore()
    base_arr = _make_rgba(32, 24)
    proj_dir = tmp_path / "orig.cxproj"
    manifest = store.init_project(proj_dir, CanonicalRaster(data=base_arr), source_filename="a.png")
    manifest.extra["custom_bundle_meta"] = {"author": "tester", "v": 2}

    # Segment 1: rect piece with replacement blob
    s1 = SegmentRecord(
        id=manifest.allocate_segment_id(),
        name="Rect 1",
        kind=SegmentKind.RECT,
        state=SegmentState.REPLACED,
        z=1,
        bbox=RectI(2, 3, 10, 8),
        export_rect=RectI(2, 3, 10, 8),
        extra={"custom_seg_note": "keep-me"},
    )
    manifest.segments.append(s1)
    p1_orig = base_arr[3:11, 2:12].copy()
    store.save_piece(proj_dir, manifest, s1, p1_orig)
    p1_edit = _make_rgba(10, 8, seed_offset=77)
    p1_sha = canonical_raster_sha256(p1_edit)
    store.store_blob(proj_dir, p1_edit, p1_sha)
    s1.content.current = ContentRef(path=f"blobs/{p1_sha}.png", raster_sha256=p1_sha)

    # Segment 2: polygon piece with binary mask
    s2 = SegmentRecord(
        id=manifest.allocate_segment_id(),
        name="Poly 2",
        kind=SegmentKind.POLYGON,
        state=SegmentState.EXPORTED,
        z=2,
        bbox=RectI(14, 6, 12, 10),
        export_rect=RectI(14, 6, 12, 10),
    )
    manifest.segments.append(s2)
    p2_orig = base_arr[6:16, 14:26].copy()
    m2 = np.zeros((10, 12), dtype=np.uint8)
    m2[2:8, 3:10] = 255
    store.save_piece(proj_dir, manifest, s2, p2_orig, mask=m2)

    # 16-bit ownership map
    own = np.zeros((24, 32), dtype=np.uint16)
    own[:12, :] = 1
    own[12:, :] = 2
    own[0, 0] = 4096
    own[23, 31] = 65535
    store.save_ownership(proj_dir, manifest, own, id_table={"1": "s0001", "2": "s0002"})
    store.save_manifest(proj_dir, manifest)

    bundle_path = tmp_path / "archive.cxpz"
    returned_bundle = export_bundle(proj_dir, bundle_path)
    assert returned_bundle == bundle_path
    assert bundle_path.is_file()

    # Check forward-slash archive paths inside zip
    with zipfile.ZipFile(bundle_path, "r") as zf:
        names = zf.namelist()
        assert all("\\" not in n for n in names)
        assert "manifest.json" in names
        assert "base.png" in names
        assert "ownership.png" in names
        assert "pieces/s0001.png" in names
        assert "pieces/s0002.png" in names
        assert "masks/s0002.mask.png" in names
        assert f"blobs/{p1_sha}.png" in names

    dest_dir = tmp_path / "imported.cxproj"
    import_bundle(bundle_path, dest_dir)
    assert (dest_dir / "manifest.json").read_bytes() == (proj_dir / "manifest.json").read_bytes()

    m_loaded, base_loaded, patches_loaded, masks_loaded, own_loaded = store.load_project(dest_dir)
    assert m_loaded.project_id == manifest.project_id
    assert m_loaded.extra == {"custom_bundle_meta": {"author": "tester", "v": 2}}
    assert m_loaded.get_segment("s0001").extra == {"custom_seg_note": "keep-me"}
    assert base_loaded is not None and np.array_equal(base_loaded.data, base_arr)
    assert np.array_equal(patches_loaded["s0001"], p1_edit)
    assert np.array_equal(patches_loaded["s0002"], p2_orig)
    assert np.array_equal(masks_loaded["s0002"], m2)
    assert own_loaded is not None and np.array_equal(own_loaded, own)


@pytest.mark.parametrize(
    "malicious_member",
    [
        "../evil.txt",
        "pieces/../../evil.png",
        "/etc/passwd",
        "C:/Windows/win.ini",
        "pieces\\..\\evil.png",
    ],
)
def test_import_bundle_rejects_zip_slip_and_unsafe_paths(
    tmp_path: Path, malicious_member: str
) -> None:
    store = ProjectStore()
    valid_proj = tmp_path / "valid.cxproj"
    store.init_project(valid_proj, CanonicalRaster(data=_make_rgba(8, 8)))
    manifest_bytes = (valid_proj / "manifest.json").read_bytes()

    bad_zip = tmp_path / "malicious.cxpz"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("manifest.json", manifest_bytes)
        if "\\" in malicious_member:
            # Patch raw zip bytes so literal backslash stays unnormalized by zipfile on Windows
            ph = "X" * len(malicious_member)
            zf.writestr(ph, b"pwned")
        else:
            zf.writestr(malicious_member, b"pwned")

    if "\\" in malicious_member:
        raw = bad_zip.read_bytes().replace(
            ("X" * len(malicious_member)).encode("ascii"),
            malicious_member.encode("ascii"),
        )
        bad_zip.write_bytes(raw)

    target_dir = tmp_path / "extract_target"
    with pytest.raises(ComixError) as exc_info:
        import_bundle(bad_zip, target_dir)
    assert exc_info.value.code is ErrorCode.E_CORRUPT_FILE
    assert not (tmp_path / "evil.txt").exists()
    assert not (tmp_path / "evil.png").exists()


def test_extract_segment_id_from_stem_cases() -> None:
    assert extract_segment_id_from_stem("s0007") == "s0007"
    assert extract_segment_id_from_stem("S0007") == "s0007"
    assert extract_segment_id_from_stem("portrait_s0007_edited") == "s0007"
    assert extract_segment_id_from_stem("s0007-v2") == "s0007"
    assert extract_segment_id_from_stem("cheek_S00123_edit") == "s00123"
    # Embedded inside alphanumeric token or too few digits -> None
    assert extract_segment_id_from_stem("as0007") is None
    assert extract_segment_id_from_stem("s0007b") is None
    assert extract_segment_id_from_stem("s007") is None
    assert extract_segment_id_from_stem("random_notes") is None
    # Ambiguous multiple distinct IDs in a single filename -> None
    assert extract_segment_id_from_stem("s0001_vs_s0002") is None


def test_batch_import_matching_validation_and_export(tmp_path: Path) -> None:
    codec = Codec()
    store = ProjectStore(codec=codec)
    base_arr = _make_rgba(64, 48)
    proj_dir = tmp_path / "batch.cxproj"
    manifest = store.init_project(proj_dir, CanonicalRaster(data=base_arr))

    # Create segments s0001..s0006
    specs = [
        ("s0001", RectI(0, 0, 12, 10), SegmentKind.RECT, False),
        ("s0002", RectI(12, 0, 14, 12), SegmentKind.POLYGON, True),
        ("s0003", RectI(26, 0, 10, 10), SegmentKind.RECT, False),
        ("s0004", RectI(0, 12, 16, 16), SegmentKind.RECT, False),
        ("s0005", RectI(16, 12, 8, 8), SegmentKind.RECT, False),
        ("s0006", RectI(24, 12, 10, 12), SegmentKind.RECT, False),
    ]
    patches_for_export: dict[str, np.ndarray] = {}
    masks_for_export: dict[str, np.ndarray] = {}
    for expected_id, rect, kind, has_mask in specs:
        sid = manifest.allocate_segment_id()
        assert sid == expected_id
        seg = SegmentRecord(
            id=sid,
            name=f"Seg {sid}",
            kind=kind,
            state=SegmentState.DRAFT,
            z=1,
            bbox=rect,
            export_rect=rect,
        )
        manifest.segments.append(seg)
        patches_for_export[sid] = base_arr[rect.y : rect.y2, rect.x : rect.x2].copy()
        if has_mask:
            m = np.zeros((rect.h, rect.w), dtype=np.uint8)
            m[1:-1, 1:-1] = 255
            masks_for_export[sid] = m

    export_dir = tmp_path / "exported_pieces"
    exported_files = export_batch_pieces(
        proj_dir,
        manifest,
        patches_for_export,
        masks_for_export,
        export_dir,
        store,
    )
    exported_names = {p.name for p in exported_files}
    assert "s0001.png" in exported_names
    assert "s0002.png" in exported_names
    assert "s0002.mask.png" in exported_names
    assert "s0001.mask.png" not in exported_names

    # Build batch import folder covering all cases
    in_dir = tmp_path / "incoming"
    in_dir.mkdir()

    # 1. Case-insensitive stem match: S0001.PNG (edited)
    s1_edited = patches_for_export["s0001"].copy()
    s1_edited[0, 0] = (255, 0, 128, 255)
    save_png(
        s1_edited,
        in_dir / "S0001.PNG",
        text_metadata={PNG_TEXT_KEY: f"{manifest.project_id}/s0001"},
    )

    # 2. Decorated stem match without tEXt (stripped by editor): cheek_s0002_edit.png (edited)
    s2_edited = patches_for_export["s0002"].copy()
    s2_edited[3, 3] = (10, 240, 20, 200)
    save_png(s2_edited, in_dir / "cheek_s0002_edit.png")

    # 3. Unchanged file: s0003.png identical to original
    save_png(patches_for_export["s0003"], in_dir / "s0003.png")

    # 4. Wrong size: s0004_resized.png -> E_SIZE_MISMATCH
    save_png(_make_rgba(15, 16), in_dir / "s0004_resized.png")

    # 5. Mismatched tEXt tag: s0005.png tagged for different project -> E_PROJECT_MISMATCH
    save_png(
        patches_for_export["s0005"],
        in_dir / "s0005.png",
        text_metadata={PNG_TEXT_KEY: "other-project-uuid/s0005"},
    )

    # 6. Corrupt PNG: s0006.png -> E_CORRUPT_FILE
    (in_dir / "s0006.png").write_bytes(b"\x89PNG\r\n\x1a\ncorrupt-payload")

    # 7. Unknown ID: s0099.png -> E_UNKNOWN_ID
    save_png(_make_rgba(10, 10), in_dir / "s0099.png")

    # 8. Unmatched filename with same dimensions as s0004 (must NOT guess by dimensions!)
    save_png(_make_rgba(16, 16), in_dir / "mystery_edit.png")

    accepted, report = match_batch_import_folder(
        in_dir,
        manifest,
        codec,
        canonical_raster_sha256,
    )

    assert set(report.matched) == {"s0001", "s0002"}
    assert set(accepted.keys()) == {"s0001", "s0002"}
    assert np.array_equal(accepted["s0001"].data, s1_edited)
    assert np.array_equal(accepted["s0002"].data, s2_edited)

    assert report.unchanged == ("s0003",)
    assert report.unmatched == ("mystery_edit.png",)

    assert report.rejected["s0004_resized.png"][0] is ErrorCode.E_SIZE_MISMATCH
    assert "16x16" in report.rejected["s0004_resized.png"][1]
    assert "15x16" in report.rejected["s0004_resized.png"][1]
    assert report.rejected["s0005.png"][0] is ErrorCode.E_PROJECT_MISMATCH
    assert report.rejected["s0006.png"][0] is ErrorCode.E_CORRUPT_FILE
    assert report.rejected["s0099.png"][0] is ErrorCode.E_UNKNOWN_ID


def test_batch_import_rejects_duplicate_files_for_same_segment_and_16bit_non_exact(
    tmp_path: Path,
) -> None:
    codec = Codec()
    store = ProjectStore(codec=codec)
    base_arr = _make_rgba(20, 20)
    proj_dir = tmp_path / "dup.cxproj"
    manifest = store.init_project(proj_dir, CanonicalRaster(data=base_arr))

    s1 = SegmentRecord(
        id=manifest.allocate_segment_id(),
        name="S1",
        kind=SegmentKind.RECT,
        state=SegmentState.EXPORTED,
        z=1,
        bbox=RectI(0, 0, 8, 8),
        export_rect=RectI(0, 0, 8, 8),
    )
    s2 = SegmentRecord(
        id=manifest.allocate_segment_id(),
        name="S2",
        kind=SegmentKind.RECT,
        state=SegmentState.EXPORTED,
        z=2,
        bbox=RectI(8, 0, 4, 4),
        export_rect=RectI(8, 0, 4, 4),
    )
    manifest.segments.extend([s1, s2])
    store.save_piece(proj_dir, manifest, s1, base_arr[0:8, 0:8].copy())
    store.save_piece(proj_dir, manifest, s2, base_arr[0:4, 8:12].copy())
    store.save_manifest(proj_dir, manifest)

    in_dir = tmp_path / "dup_in"
    in_dir.mkdir()
    save_png(_make_rgba(8, 8, 1), in_dir / "s0001_v1.png")
    save_png(_make_rgba(8, 8, 2), in_dir / "S0001_v2.png")

    # Non-exact 16-bit PNG for s0002 -> E_BIT_DEPTH
    arr16 = np.full((4, 4, 4), 12345, dtype=np.uint16)
    with (in_dir / "s0002.png").open("wb") as fh:
        png.Writer(width=4, height=4, greyscale=False, alpha=True, bitdepth=16).write(
            fh, arr16.reshape((4, 16)).tolist()
        )

    accepted, report = match_batch_import_folder(
        in_dir, manifest, codec, canonical_raster_sha256
    )
    assert accepted == {}
    assert report.matched == ()
    assert report.rejected["s0001_v1.png"][0] is ErrorCode.E_UNKNOWN_ID
    assert report.rejected["S0001_v2.png"][0] is ErrorCode.E_UNKNOWN_ID
    assert report.rejected["s0002.png"][0] is ErrorCode.E_BIT_DEPTH


def test_store_save_reopen_without_base_png_and_preserves_extras(tmp_path: Path) -> None:
    store = ProjectStore()
    base_arr = _make_rgba(32, 32)
    proj_dir = tmp_path / "no_base.cxproj"
    manifest = store.init_project(proj_dir, CanonicalRaster(data=base_arr))
    manifest.extra["custom_root_key"] = {"workflow": "partition-rebuild"}

    s1 = SegmentRecord(
        id=manifest.allocate_segment_id(),
        name="Left Half",
        kind=SegmentKind.PARTITION,
        state=SegmentState.EXPORTED,
        z=1,
        bbox=RectI(0, 0, 16, 32),
        export_rect=RectI(0, 0, 16, 32),
        extra={"custom_seg_key": 42},
    )
    s2 = SegmentRecord(
        id=manifest.allocate_segment_id(),
        name="Right Half",
        kind=SegmentKind.PARTITION,
        state=SegmentState.REPLACED,
        z=2,
        bbox=RectI(16, 0, 16, 32),
        export_rect=RectI(16, 0, 16, 32),
        extra={"custom_seg_key": 99},
    )
    manifest.segments.extend([s1, s2])

    p1 = base_arr[:, :16].copy()
    m1 = np.full((32, 16), 255, dtype=np.uint8)
    store.save_piece(proj_dir, manifest, s1, p1, mask=m1)

    p2_orig = base_arr[:, 16:].copy()
    m2 = np.full((32, 16), 255, dtype=np.uint8)
    store.save_piece(proj_dir, manifest, s2, p2_orig, mask=m2)
    p2_replaced = _make_rgba(16, 32, seed_offset=55)
    p2_sha = canonical_raster_sha256(p2_replaced)
    store.store_blob(proj_dir, p2_replaced, p2_sha)
    s2.content.current = ContentRef(path=f"blobs/{p2_sha}.png", raster_sha256=p2_sha)

    own = np.ones((32, 32), dtype=np.uint16)
    own[:, 16:] = 2
    store.save_ownership(proj_dir, manifest, own, id_table={"1": "s0001", "2": "s0002"})
    store.save_manifest(proj_dir, manifest)

    # Delete base.png on disk to simulate manifest-only / piece-only reconstruction project
    (proj_dir / "base.png").unlink()
    assert not (proj_dir / "base.png").exists()

    # Repeated save/reopen cycles without base.png
    current_dir = proj_dir
    for cycle in range(3):
        m_loaded, base_loaded, patches, masks, own_loaded = store.load_project(current_dir)
        assert base_loaded is None
        assert m_loaded.extra == {"custom_root_key": {"workflow": "partition-rebuild"}}
        assert m_loaded.get_segment("s0001").extra == {"custom_seg_key": 42}
        assert m_loaded.get_segment("s0002").extra == {"custom_seg_key": 99}
        assert np.array_equal(patches["s0001"], p1)
        assert np.array_equal(patches["s0002"], p2_replaced)
        assert np.array_equal(masks["s0001"], m1)
        assert np.array_equal(masks["s0002"], m2)
        assert own_loaded is not None and np.array_equal(own_loaded, own)

        next_dir = tmp_path / f"resaved_{cycle}.cxproj"
        store.save_project(
            next_dir,
            m_loaded,
            base_raster=base_loaded,
            patches=patches,
            masks=masks,
            ownership=own_loaded,
            source_project_dir=current_dir,
        )
        assert not (next_dir / "base.png").exists()
        current_dir = next_dir
