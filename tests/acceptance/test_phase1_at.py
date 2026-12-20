"""Executable Phase 1 [MVP] Acceptance Test Suite (AT-01..AT-13 subsets).

Tests strictly against ``EngineProtocol``, ``CodecProtocol``, and ``ProjectStoreProtocol``
(plus ``DocumentController`` / ``ViewportWidget`` when integrated). When tested standalone
before parallel workers merge, fixtures cleanly xfail via ``conftest.py``.
"""

from __future__ import annotations

import inspect
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from comix_imgedit.contracts import (
    PNG_TEXT_KEY,
    CanonicalRaster,
    CodecProtocol,
    ComixError,
    ContentRef,
    EngineProtocol,
    ErrorCode,
    ProjectManifest,
    ProjectStoreProtocol,
    RectI,
    ReplacePreviewStats,
    SegmentKind,
    SegmentRecord,
    SegmentState,
)
from scripts.make_fixtures import unique_rgba


def _read_png_ihdr_wh(png_path: Path) -> tuple[int, int]:
    """Read exact PNG IHDR (width, height) directly from the PNG header bytes."""
    raw = png_path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n", "Not a valid PNG signature"
    chunk_len, chunk_type = struct.unpack(">I4s", raw[8:16])
    assert chunk_type == b"IHDR" and chunk_len >= 8
    width, height = struct.unpack(">II", raw[16:24])
    return int(width), int(height)


class _ProtocolWorkflowHarness:
    """Reference workflow harness executing solely through Engine/Codec/ProjectStore protocols.

    Mirrors ``DocumentController`` semantics over the frozen protocol contracts so AT-07
    and AT-13 execute end-to-end against real ``Engine`` + ``Codec`` + ``ProjectStore``,
    and also cross-checks ``DocumentController`` when ``comix_imgedit.app.document`` is
    present.
    """

    def __init__(
        self,
        engine: EngineProtocol,
        codec: CodecProtocol,
        store: ProjectStoreProtocol,
        check_segment_metadata_fn: Any,
        project_dir: Path,
        base_raster: CanonicalRaster,
        source_filename: str = "source.png",
    ) -> None:
        self.engine = engine
        self.codec = codec
        self.store = store
        self.check_meta = check_segment_metadata_fn
        self.project_dir = project_dir
        self.base_canonical = base_raster
        self.base = base_raster.data.copy()
        self.manifest: ProjectManifest = store.init_project(
            project_dir, base_raster, source_filename=source_filename
        )
        self.patches: dict[str, np.ndarray] = {}
        self.masks: dict[str, np.ndarray] = {}
        undo_entry_t = tuple[str, ContentRef | None, SegmentState, ContentRef, SegmentState]
        self._undo_stack: list[undo_entry_t] = []
        self._redo_stack: list[undo_entry_t] = []

    @property
    def composite(self) -> np.ndarray:
        return self.engine.composite_all(
            self.base, self.manifest.segments, self.patches, self.masks
        )

    def document_state_hash(self) -> str:
        """Combined hash of composite raster and serialized manifest state."""
        import hashlib
        import json

        comp_sha = self.engine.raster_sha256(self.composite)
        manifest_bytes = json.dumps(self.manifest.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(comp_sha.encode("ascii") + b"|" + manifest_bytes).hexdigest()

    def add_and_export_rect(self, rect: RectI, name: str = "patch") -> tuple[SegmentRecord, Path]:
        validated = self.engine.validate_rect(
            rect, self.manifest.canvas.width, self.manifest.canvas.height
        )
        seg_id = self.manifest.allocate_segment_id()
        seg = SegmentRecord(
            id=seg_id,
            name=name,
            kind=SegmentKind.RECT,
            state=SegmentState.EXPORTED,
            z=len(self.manifest.segments) + 1,
            bbox=validated,
            export_rect=validated,
        )
        self.manifest.segments.append(seg)
        patch = self.engine.extract_patch(self.base, validated)
        piece_path = self.store.save_piece(self.project_dir, self.manifest, seg, patch)
        self.store.save_manifest(self.project_dir, self.manifest)
        return seg, piece_path

    def prepare_replace(
        self, seg_id: str, png_path: Path
    ) -> tuple[CanonicalRaster, ReplacePreviewStats]:
        seg = self.manifest.get_segment(seg_id)
        if seg is None:
            raise ComixError(ErrorCode.E_UNKNOWN_ID, f"Unknown segment ID: {seg_id}")
        decoded = self.codec.decode_image(png_path, confirm_16bit_downconvert=False)
        self.check_meta(decoded, self.manifest.project_id, seg.id)
        orig_patch = self.engine.extract_patch(
            self.base, seg.export_rect, mask=self.masks.get(seg.id), bbox=seg.bbox
        )
        stats = self.engine.compute_replace_stats(
            orig_patch,
            decoded.data,
            mask=self.masks.get(seg.id),
            bbox=seg.bbox,
            export_rect=seg.export_rect,
        )
        return decoded, stats

    def apply_replace(
        self, seg_id: str, replacement: CanonicalRaster, source_name: str = "edit.png"
    ) -> None:
        seg = self.manifest.get_segment(seg_id)
        if seg is None:
            raise ComixError(ErrorCode.E_UNKNOWN_ID, f"Unknown segment ID: {seg_id}")
        sha = self.engine.raster_sha256(replacement.data)
        self.store.store_blob(
            self.project_dir,
            replacement.data,
            sha,
            icc_profile=self.base_canonical.icc_profile,
        )
        prev_ref = seg.content.current
        prev_state = seg.state
        new_ref = ContentRef(
            path=f"blobs/{sha}.png",
            raster_sha256=sha,
            imported_from=source_name,
        )
        seg.content.current = new_ref
        seg.state = SegmentState.REPLACED
        seg.revision += 1
        self.patches[seg.id] = replacement.data.copy()
        self._undo_stack.append((seg.id, prev_ref, prev_state, new_ref, SegmentState.REPLACED))
        self._redo_stack.clear()
        self.store.save_manifest(self.project_dir, self.manifest)

    def _restore_ref(self, seg: SegmentRecord, ref: ContentRef | None, state: SegmentState) -> None:
        seg.content.current = ref
        seg.state = state
        if ref is None:
            self.patches.pop(seg.id, None)
        else:
            blob = self.store.load_blob(self.project_dir, ref.path)
            self.patches[seg.id] = blob.data.copy()
        self.store.save_manifest(self.project_dir, self.manifest)

    def undo(self) -> None:
        if not self._undo_stack:
            return
        seg_id, prev_ref, prev_state, new_ref, new_state = self._undo_stack.pop()
        seg = self.manifest.get_segment(seg_id)
        assert seg is not None
        self._restore_ref(seg, prev_ref, prev_state)
        self._redo_stack.append((seg_id, prev_ref, prev_state, new_ref, new_state))

    def redo(self) -> None:
        if not self._redo_stack:
            return
        seg_id, prev_ref, prev_state, new_ref, new_state = self._redo_stack.pop()
        seg = self.manifest.get_segment(seg_id)
        assert seg is not None
        self._restore_ref(seg, new_ref, new_state)
        self._undo_stack.append((seg_id, prev_ref, prev_state, new_ref, new_state))


# ==============================================================================
# AT-01: Pixel-exact rectangular patch export
# ==============================================================================


def test_at01_synthetic_1920x1080_patch_export(
    engine: EngineProtocol,
    codec: CodecProtocol,
    store: ProjectStoreProtocol,
    synthetic_fixtures: dict[str, Path],
    tmp_path: Path,
) -> None:
    """AT-01: 1920x1080 reference canvas, 32x32 patch at (640, 300) exports exact slice."""
    base_canonical = codec.decode_image(synthetic_fixtures["ref_1920x1080"])
    base = base_canonical.data
    assert base.shape == (1080, 1920, 4)

    rect = engine.validate_rect(RectI(640, 300, 32, 32), 1920, 1080)
    expected_slice = base[300:332, 640:672]
    assert expected_slice.shape == (32, 32, 4)
    assert expected_slice.shape[0] * expected_slice.shape[1] == 1024

    project_dir = tmp_path / "proj_at01"
    manifest = store.init_project(project_dir, base_canonical, source_filename="ref_1920x1080.png")
    seg = SegmentRecord(
        id=manifest.allocate_segment_id(),
        name="at01_patch",
        kind=SegmentKind.RECT,
        state=SegmentState.EXPORTED,
        z=1,
        bbox=rect,
        export_rect=rect,
    )
    manifest.segments.append(seg)
    patch = engine.extract_patch(base, rect)
    piece_path = store.save_piece(project_dir, manifest, seg, patch)

    assert _read_png_ihdr_wh(piece_path) == (32, 32)
    decoded_piece = codec.decode_image(piece_path)
    assert decoded_piece.width == 32 and decoded_piece.height == 32
    assert decoded_piece.width * decoded_piece.height == 1024
    assert engine.rasters_equal(decoded_piece.data, expected_slice, mode="strict")
    assert engine.raster_sha256(decoded_piece.data) == engine.raster_sha256(expected_slice)


def test_at01_denmark_manga_panel_patch_export(
    engine: EngineProtocol,
    codec: CodecProtocol,
    store: ProjectStoreProtocol,
    denmark_panel_path: Path,
    tmp_path: Path,
) -> None:
    """AT-01: (640, 300, 32, 32) on test-image/denmark_manga_panel.png (skips if absent)."""
    base_canonical = codec.decode_image(denmark_panel_path)
    base = base_canonical.data
    rect = engine.validate_rect(
        RectI(640, 300, 32, 32), base_canonical.width, base_canonical.height
    )
    expected_slice = base[300:332, 640:672]

    project_dir = tmp_path / "proj_at01_denmark"
    manifest = store.init_project(
        project_dir, base_canonical, source_filename=denmark_panel_path.name
    )
    seg = SegmentRecord(
        id=manifest.allocate_segment_id(),
        name="denmark_patch",
        kind=SegmentKind.RECT,
        state=SegmentState.EXPORTED,
        z=1,
        bbox=rect,
        export_rect=rect,
    )
    manifest.segments.append(seg)
    patch = engine.extract_patch(base, rect)
    piece_path = store.save_piece(project_dir, manifest, seg, patch)

    assert _read_png_ihdr_wh(piece_path) == (32, 32)
    decoded_piece = codec.decode_image(piece_path)
    assert decoded_piece.width * decoded_piece.height == 1024
    assert engine.rasters_equal(decoded_piece.data, expected_slice, mode="strict")


# ==============================================================================
# AT-02: Lossless no-op round trip (edge rects, tiny rects, real images, >=200 Hypothesis)
# ==============================================================================


def _assert_noop_round_trip(
    engine: EngineProtocol,
    codec: CodecProtocol,
    base_canonical: CanonicalRaster,
    rect: RectI,
    work_dir: Path,
) -> None:
    base = base_canonical.data
    w, h = base_canonical.width, base_canonical.height
    validated = engine.validate_rect(rect, w, h)
    base_sha = engine.raster_sha256(base)

    # 1. Extract & export piece PNG
    patch = engine.extract_patch(base, validated)
    piece_png = work_dir / "piece.png"
    codec.save_png(patch, piece_png, icc_profile=base_canonical.icc_profile)

    # 2. Reimport unchanged piece PNG
    reimported = codec.decode_image(piece_png)
    assert engine.rasters_equal(reimported.data, patch, mode="strict")

    # 3. Composite & export full canvas PNG
    composited = engine.composite_patch(base, reimported.data, validated)
    assert engine.rasters_equal(composited, base, mode="strict")
    assert engine.raster_sha256(composited) == base_sha

    canvas_png = work_dir / "canvas_out.png"
    codec.save_png(composited, canvas_png, icc_profile=base_canonical.icc_profile)
    redecoded_canvas = codec.decode_image(canvas_png)
    assert engine.rasters_equal(redecoded_canvas.data, base, mode="strict")
    assert engine.raster_sha256(redecoded_canvas.data) == base_sha


@pytest.mark.parametrize(
    "rect",
    [
        RectI(0, 0, 32, 32),  # top-left corner (touches top & left)
        RectI(480, 0, 32, 24),  # top-right corner (touches top & right on 512x512)
        RectI(0, 490, 25, 22),  # bottom-left corner (touches bottom & left)
        RectI(475, 507, 37, 5),  # bottom-right corner + 37x5 non-square
        RectI(255, 255, 1, 1),  # 1x1 single pixel
        RectI(103, 211, 37, 5),  # interior 37x5 non-square
        RectI(40, 40, 64, 64),  # inside transparent A==0 nonzero-RGB quadrant of square_512
        RectI(0, 0, 512, 512),  # full-canvas rect
    ],
    ids=[
        "touch_top_left",
        "touch_top_right",
        "touch_bottom_left",
        "touch_bottom_right_37x5",
        "1x1_pixel",
        "interior_37x5",
        "transparent_nonzero_rgb_quadrant",
        "full_canvas",
    ],
)
def test_at02_noop_round_trip_synthetic_edges_and_shapes(
    engine: EngineProtocol,
    codec: CodecProtocol,
    synthetic_fixtures: dict[str, Path],
    rect: RectI,
    tmp_path: Path,
) -> None:
    """AT-02: No-op round trip preserves strict equality & raster_sha256 across edge rects."""
    base_canonical = codec.decode_image(synthetic_fixtures["square_512"])
    _assert_noop_round_trip(engine, codec, base_canonical, rect, tmp_path)


@pytest.mark.parametrize("fixture_name", ["denmark_panel_path", "portrait_fixture_path"])
def test_at02_noop_round_trip_real_fixtures(
    request: pytest.FixtureRequest,
    engine: EngineProtocol,
    codec: CodecProtocol,
    fixture_name: str,
    tmp_path: Path,
) -> None:
    """AT-02: No-op round trip on real manga/portrait fixtures (skips cleanly if absent)."""
    img_path: Path = request.getfixturevalue(fixture_name)
    base_canonical = codec.decode_image(img_path)
    w, h = base_canonical.width, base_canonical.height
    rects = [
        RectI(0, 0, min(64, w), min(64, h)),
        RectI(w - min(37, w), h - min(5, h), min(37, w), min(5, h)),
        RectI(w // 2, h // 2, 1, 1),
    ]
    for idx, r in enumerate(rects):
        sub = tmp_path / f"case_{idx}"
        sub.mkdir(parents=True, exist_ok=True)
        _assert_noop_round_trip(engine, codec, base_canonical, r, sub)


@st.composite
def _valid_rect_for_canvas(draw: st.DrawFn, canvas_w: int, canvas_h: int) -> RectI:
    x = draw(st.integers(min_value=0, max_value=canvas_w - 1))
    y = draw(st.integers(min_value=0, max_value=canvas_h - 1))
    w = draw(st.integers(min_value=1, max_value=canvas_w - x))
    h = draw(st.integers(min_value=1, max_value=canvas_h - y))
    return RectI(x=x, y=y, w=w, h=h)


def test_at02_hypothesis_200_random_rects_noop_round_trip(
    engine: EngineProtocol,
    codec: CodecProtocol,
    tmp_path: Path,
) -> None:
    """AT-02: Hypothesis >= 200 random rects verifying strict equality & identical raster_sha256."""
    canvas_w, canvas_h = 128, 96
    base = unique_rgba(canvas_w, canvas_h)
    base_sha = engine.raster_sha256(base)
    work_dir = tmp_path / "hyp_at02"
    work_dir.mkdir(parents=True, exist_ok=True)
    piece_path = work_dir / "hyp_piece.png"

    @settings(
        max_examples=210,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    @given(rect=_valid_rect_for_canvas(canvas_w, canvas_h))
    def _prop(rect: RectI) -> None:
        validated = engine.validate_rect(rect, canvas_w, canvas_h)
        patch = engine.extract_patch(base, validated)
        codec.save_png(patch, piece_path, compress_level=1)
        reimported = codec.decode_image(piece_path)
        assert engine.rasters_equal(reimported.data, patch, mode="strict")
        composited = engine.composite_patch(base, reimported.data, validated)
        assert engine.rasters_equal(composited, base, mode="strict")
        assert engine.raster_sha256(composited) == base_sha

    _prop()


# ==============================================================================
# AT-03: Single-pixel coordinate precision on non-square patch (37x19)
# ==============================================================================


@pytest.mark.parametrize(
    ("u", "v", "label"),
    [
        (0, 0, "top_left"),
        (36, 0, "top_right"),
        (0, 18, "bottom_left"),
        (36, 18, "bottom_right"),
        (18, 9, "center"),
    ],
)
def test_at03_single_pixel_edit_lands_at_exact_coordinate(
    engine: EngineProtocol,
    codec: CodecProtocol,
    u: int,
    v: int,
    label: str,
    tmp_path: Path,
) -> None:
    """AT-03: 1-pixel edit at 4 corners & center of 37x19 patch changes strictly (x+u, y+v)."""
    base = unique_rgba(320, 240)
    rect = engine.validate_rect(RectI(x=73, y=59, w=37, h=19), 320, 240)
    patch = engine.extract_patch(base, rect)
    assert patch.shape == (19, 37, 4)

    edited_patch = patch.copy()
    orig_px = edited_patch[v, u].copy()
    new_px = (orig_px ^ np.array([0xFF, 0x55, 0xAA, 0x00], dtype=np.uint8)).astype(np.uint8)
    new_px[3] = np.uint8(255 if orig_px[3] != 255 else 200)
    assert not np.array_equal(new_px, orig_px)
    edited_patch[v, u] = new_px

    png_path = tmp_path / f"at03_{label}.png"
    codec.save_png(edited_patch, png_path)
    reloaded = codec.decode_image(png_path)

    stats = engine.compute_replace_stats(patch, reloaded.data)
    assert stats.changed_inside_mask == 1
    assert stats.changed_outside_mask == 0

    composited = engine.composite_patch(base, reloaded.data, rect)
    diff_yx = np.argwhere(np.any(composited != base, axis=2))
    assert diff_yx.shape == (1, 2), f"Expected strictly 1 changed pixel, got {diff_yx}"
    changed_y, changed_x = int(diff_yx[0, 0]), int(diff_yx[0, 1])
    assert (changed_x, changed_y) == (rect.x + u, rect.y + v)
    assert np.array_equal(composited[rect.y + v, rect.x + u], new_px)


# ==============================================================================
# AT-04: Exterior pixel isolation (rect subset + Phase 2 curved mask xfail)
# ==============================================================================


def test_at04_rect_noise_replacement_leaves_outside_strictly_equal(
    engine: EngineProtocol,
    codec: CodecProtocol,
    tmp_path: Path,
) -> None:
    """AT-04 (rect subset): Random noise inside rect leaves every outside pixel untouched."""
    base = unique_rgba(256, 192)
    rect = engine.validate_rect(RectI(x=41, y=29, w=67, h=53), 256, 192)

    rng = np.random.default_rng(seed=20261220)
    noise_patch = rng.integers(0, 256, size=(rect.h, rect.w, 4), dtype=np.uint8)

    noise_png = tmp_path / "noise.png"
    codec.save_png(noise_patch, noise_png)
    decoded_noise = codec.decode_image(noise_png)

    composited = engine.composite_patch(base, decoded_noise.data, rect)

    # Inside rect strictly equals noise
    inside_comp = composited[rect.y : rect.y2, rect.x : rect.x2]
    assert engine.rasters_equal(inside_comp, noise_patch, mode="strict")

    # Outside rect strictly equals base (every single pixel across all 4 channels)
    outside_mask = np.ones((192, 256), dtype=bool)
    outside_mask[rect.y : rect.y2, rect.x : rect.x2] = False
    assert np.array_equal(composited[outside_mask], base[outside_mask])


def test_at04_curved_vector_mask_exterior_isolation(engine: EngineProtocol) -> None:
    """AT-04 (curved vector mask subset): exterior pixels remain strictly unchanged."""
    from comix_imgedit.core.rasterizer import rasterize_path, tight_bbox_from_mask

    base = unique_rgba(256, 192)
    cmds = [
        ["M", 80.0, 60.0],
        ["C", 110.0, 35.0, 170.0, 45.0, 180.0, 96.0],
        ["C", 185.0, 145.0, 100.0, 155.0, 80.0, 60.0],
        ["Z"],
    ]
    full_mask = rasterize_path(cmds, 256, 192)
    bbox, mask_crop = tight_bbox_from_mask(full_mask)
    rng = np.random.default_rng(42)
    noise = rng.integers(0, 256, size=(bbox.h, bbox.w, 4), dtype=np.uint8)
    out = engine.composite_patch(base, noise, bbox, mask=mask_crop, bbox=bbox)
    assert np.array_equal(out[full_mask == 0], base[full_mask == 0])
    sub_out = out[bbox.y : bbox.y2, bbox.x : bbox.x2]
    assert np.array_equal(sub_out[mask_crop > 0], noise[mask_crop > 0])


# ==============================================================================
# AT-07: Validation & rejection safety (MVP subset)
# ==============================================================================


def test_at07_rejections_preserve_document_hash_and_accept_rgb_with_notice(
    engine: EngineProtocol,
    codec: CodecProtocol,
    store: ProjectStoreProtocol,
    check_segment_metadata_fn: Any,
    document_controller_cls: Any,
    synthetic_fixtures: dict[str, Path],
    tmp_path: Path,
) -> None:
    """AT-07: Verify E_UNKNOWN_ID, E_SIZE_MISMATCH, E_CORRUPT_FILE, E_PROJECT_MISMATCH,
    E_BIT_DEPTH leave document hash unchanged, while RGB without alpha is accepted with notice.
    """
    base_canonical = codec.decode_image(synthetic_fixtures["square_512"])
    wf = _ProtocolWorkflowHarness(
        engine=engine,
        codec=codec,
        store=store,
        check_segment_metadata_fn=check_segment_metadata_fn,
        project_dir=tmp_path / "proj_at07",
        base_raster=base_canonical,
        source_filename="square_512.png",
    )
    seg, valid_piece_path = wf.add_and_export_rect(RectI(64, 64, 32, 32), name="target")
    baseline_hash = wf.document_state_hash()
    baseline_comp_sha = engine.raster_sha256(wf.composite)

    # 1. Unknown ID -> E_UNKNOWN_ID
    with pytest.raises(ComixError) as exc_unknown:
        wf.prepare_replace("s9999", valid_piece_path)
    assert exc_unknown.value.code is ErrorCode.E_UNKNOWN_ID
    assert wf.document_state_hash() == baseline_hash

    # 2. Wrong size (33x32 vs expected 32x32) -> E_SIZE_MISMATCH with expected & actual sizes
    wrong_size_path = tmp_path / "wrong_33x32.png"
    codec.save_png(unique_rgba(33, 32), wrong_size_path)
    with pytest.raises(ComixError) as exc_size:
        wf.prepare_replace(seg.id, wrong_size_path)
    assert exc_size.value.code is ErrorCode.E_SIZE_MISMATCH
    msg = str(exc_size.value)
    assert ("33" in msg and "32" in msg), f"Expected & actual sizes missing in message: {msg}"
    assert wf.document_state_hash() == baseline_hash

    # 3. Truncated / corrupt PNG -> E_CORRUPT_FILE
    with pytest.raises(ComixError) as exc_corrupt:
        wf.prepare_replace(seg.id, synthetic_fixtures["corrupt_truncated"])
    assert exc_corrupt.value.code is ErrorCode.E_CORRUPT_FILE
    assert wf.document_state_hash() == baseline_hash

    # 4. Mismatched tEXt comix:segment -> E_PROJECT_MISMATCH
    mismatch_path = tmp_path / "mismatched_text.png"
    codec.save_png(
        unique_rgba(32, 32),
        mismatch_path,
        text_metadata={PNG_TEXT_KEY: "other-project-uuid/s0099"},
    )
    with pytest.raises(ComixError) as exc_proj:
        wf.prepare_replace(seg.id, mismatch_path)
    assert exc_proj.value.code is ErrorCode.E_PROJECT_MISMATCH
    assert wf.document_state_hash() == baseline_hash

    # 5. Non-exact 16-bit PNG -> E_BIT_DEPTH
    with pytest.raises(ComixError) as exc_bit:
        wf.prepare_replace(seg.id, synthetic_fixtures["nonexact_16bit"])
    assert exc_bit.value.code is ErrorCode.E_BIT_DEPTH
    assert wf.document_state_hash() == baseline_hash
    assert engine.raster_sha256(wf.composite) == baseline_comp_sha

    # Also verify exact 16-bit PNG (v % 257 == 0) decodes cleanly without E_BIT_DEPTH
    exact16 = codec.decode_image(synthetic_fixtures["exact_16bit"])
    assert exact16.data.shape == (32, 32, 4) and exact16.data.dtype == np.uint8

    # 6. RGB without alpha (32x32) -> accepted with expansion notice!
    rgb_decoded, rgb_stats = wf.prepare_replace(seg.id, synthetic_fixtures["rgb_no_alpha"])
    assert rgb_decoded.data.shape == (32, 32, 4)
    assert np.all(rgb_decoded.data[..., 3] == 255)
    assert len(rgb_decoded.notices) >= 1, "Expected notice when expanding RGB without alpha"
    assert rgb_stats.width == 32 and rgb_stats.height == 32

    # 7. If DocumentController is available, cross-check rejections against it directly too
    if document_controller_cls is not None:
        _crosscheck_document_controller_at07(
            document_controller_cls,
            engine,
            codec,
            store,
            synthetic_fixtures,
            wrong_size_path,
            mismatch_path,
            tmp_path / "doc_ctrl_at07",
        )


def _instantiate_document_controller(
    doc_cls: Any,
    engine: EngineProtocol,
    codec: CodecProtocol,
    store: ProjectStoreProtocol,
    project_dir: Path,
) -> Any:
    sig = inspect.signature(doc_cls)
    kwargs: dict[str, Any] = {}
    if "engine" in sig.parameters:
        kwargs["engine"] = engine
    if "codec" in sig.parameters:
        kwargs["codec"] = codec
    if "store" in sig.parameters:
        kwargs["store"] = store
    if "project_dir" in sig.parameters:
        kwargs["project_dir"] = project_dir
    return doc_cls(**kwargs)


def _crosscheck_document_controller_at07(
    doc_cls: Any,
    engine: EngineProtocol,
    codec: CodecProtocol,
    store: ProjectStoreProtocol,
    synthetic_fixtures: dict[str, Path],
    wrong_size_path: Path,
    mismatch_path: Path,
    proj_dir: Path,
) -> None:
    proj_dir.mkdir(parents=True, exist_ok=True)
    ctrl = _instantiate_document_controller(doc_cls, engine, codec, store, proj_dir)
    open_sig = inspect.signature(ctrl.open_image)
    if "project_dir" in open_sig.parameters:
        ctrl.open_image(synthetic_fixtures["square_512"], project_dir=proj_dir)
    else:
        ctrl.open_image(synthetic_fixtures["square_512"])

    seg_or_id = ctrl.add_rect_segment(RectI(64, 64, 32, 32))
    seg_id = seg_or_id.id if hasattr(seg_or_id, "id") else str(seg_or_id)
    ctrl.export_segment(seg_id, out_path=proj_dir / "exported.png")
    before_sha = engine.raster_sha256(ctrl.composite_raster)

    for bad_id, bad_path, expected_code in [
        ("s9999", proj_dir / "exported.png", ErrorCode.E_UNKNOWN_ID),
        (seg_id, wrong_size_path, ErrorCode.E_SIZE_MISMATCH),
        (seg_id, synthetic_fixtures["corrupt_truncated"], ErrorCode.E_CORRUPT_FILE),
        (seg_id, mismatch_path, ErrorCode.E_PROJECT_MISMATCH),
        (seg_id, synthetic_fixtures["nonexact_16bit"], ErrorCode.E_BIT_DEPTH),
    ]:
        with pytest.raises(ComixError) as exc_info:
            ctrl.prepare_replace(bad_id, bad_path)
        assert exc_info.value.code is expected_code
        assert engine.raster_sha256(ctrl.composite_raster) == before_sha


# ==============================================================================
# AT-11: Zoom independence (12.5%, 100%, 3200%)
# ==============================================================================


def test_at11_zoom_independence_across_12_5_100_3200_percent(
    engine: EngineProtocol,
    viewport_cls: Any,
    qtbot: Any,
) -> None:
    """AT-11: Rect drawn at 12.5%, 100%, and 3200% zoom yields identical integer RectI & pixels."""
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtTest import QTest

    base = unique_rgba(256, 256)
    target_x0, target_y0 = 40.0, 50.0
    target_x1, target_y1 = 72.0, 74.0  # expected RectI(40, 50, 32, 24)

    drawn_rects: list[RectI] = []
    extracted_patches: list[np.ndarray] = []

    for zoom in (0.125, 1.0, 32.0):
        vp = viewport_cls()
        qtbot.addWidget(vp)
        vp.resize(1200, 900)
        vp.show()

        # Bind raster using whichever public method ViewportWidget provides
        if hasattr(vp, "set_raster"):
            vp.set_raster(base)
        elif hasattr(vp, "set_image"):
            vp.set_image(base)
        elif hasattr(vp, "load_raster"):
            vp.load_raster(base)
        else:
            pytest.xfail("ViewportWidget has no recognized raster setter.")

        # Activate Rect selection tool
        if hasattr(vp, "set_tool"):
            try:
                vp.set_tool("rect")
            except ValueError:
                vp.set_tool("M")
        elif hasattr(vp, "activate_rect_tool"):
            vp.activate_rect_tool()

        # Set zoom level (12.5%, 100%, 3200%) and pan so target rect is well inside widget
        if hasattr(vp, "set_zoom"):
            vp.set_zoom(zoom)
        elif hasattr(vp, "zoom"):
            vp.zoom = zoom
        else:
            pytest.xfail("ViewportWidget has no set_zoom interface.")

        # Center view around target rect midpoint (56, 62) if supported so 3200% fits in 1200x900
        if hasattr(vp, "center_on"):
            vp.center_on(56.0, 62.0)
        elif hasattr(vp, "set_pan"):
            # Place canonical (40, 50) near widget (80, 80)
            vp.set_pan(80.0 - target_x0 * zoom, 80.0 - target_y0 * zoom)
        elif hasattr(vp, "_pan_x") and hasattr(vp, "_pan_y"):
            vp._pan_x = 80.0 - target_x0 * zoom
            vp._pan_y = 80.0 - target_y0 * zoom
        elif hasattr(vp, "_pan"):
            vp._pan = QPointF(80.0 - target_x0 * zoom, 80.0 - target_y0 * zoom)

        # Map canonical image coordinates -> widget coordinates via ViewportWidget transform
        if hasattr(vp, "canonical_to_widget") or hasattr(vp, "image_to_widget"):
            mapper = getattr(vp, "canonical_to_widget", None) or vp.image_to_widget
            p0_raw = mapper(target_x0, target_y0)
            p1_raw = mapper(target_x1, target_y1)
            p0 = (
                QPoint(round(p0_raw.x()), round(p0_raw.y()))
                if hasattr(p0_raw, "x")
                else QPoint(round(p0_raw[0]), round(p0_raw[1]))
            )
            p1 = (
                QPoint(round(p1_raw.x()), round(p1_raw.y()))
                if hasattr(p1_raw, "x")
                else QPoint(round(p1_raw[0]), round(p1_raw[1]))
            )
        elif hasattr(vp, "canvas_to_view"):
            p0f = vp.canvas_to_view(QPointF(target_x0, target_y0))
            p1f = vp.canvas_to_view(QPointF(target_x1, target_y1))
            p0 = QPoint(round(p0f.x()), round(p0f.y()))
            p1 = QPoint(round(p1f.x()), round(p1f.y()))
        else:
            pytest.xfail("ViewportWidget does not expose canonical->widget coordinate mapping.")

        captured: list[RectI] = []
        if hasattr(vp, "rect_drawn"):
            vp.rect_drawn.connect(captured.append)
        else:
            pytest.xfail("ViewportWidget does not expose rect_drawn signal.")

        QTest.mousePress(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p0)
        QTest.mouseMove(vp, p1)
        QTest.mouseRelease(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p1)

        assert len(captured) == 1, f"Expected rect_drawn signal at zoom={zoom}"
        rect_out = captured[0]
        drawn_rects.append(rect_out)
        extracted_patches.append(engine.extract_patch(base, rect_out))

    assert drawn_rects[0] == drawn_rects[1] == drawn_rects[2] == RectI(40, 50, 32, 24)
    assert engine.rasters_equal(extracted_patches[0], extracted_patches[1], mode="strict")
    assert engine.rasters_equal(extracted_patches[1], extracted_patches[2], mode="strict")


# ==============================================================================
# AT-12: Geometry validation (zero-area, negative, out-of-bounds -> E_INVALID_GEOMETRY)
# ==============================================================================


@pytest.mark.parametrize(
    "bad_rect",
    [
        RectI(10, 10, 0, 20),  # zero width
        RectI(10, 10, 20, 0),  # zero height
        RectI(10, 10, 0, 0),  # zero width & height
        RectI(10, 10, -5, 20),  # negative width
        RectI(10, 10, 20, -1),  # negative height
        RectI(-1, 10, 20, 20),  # negative x
        RectI(10, -4, 20, 20),  # negative y
        RectI(1900, 100, 21, 32),  # x + w > 1920
        RectI(100, 1060, 32, 21),  # y + h > 1080
        RectI(1920, 0, 1, 1),  # x == canvas_w
        RectI(0, 1080, 1, 1),  # y == canvas_h
    ],
)
def test_at12_geometry_validation_rejects_invalid_rects(
    engine: EngineProtocol,
    bad_rect: RectI,
) -> None:
    """AT-12: Zero-area, negative, and out-of-bounds rects raise E_INVALID_GEOMETRY."""
    with pytest.raises(ComixError) as exc_info:
        engine.validate_rect(bad_rect, 1920, 1080)
    assert exc_info.value.code is ErrorCode.E_INVALID_GEOMETRY


# ==============================================================================
# AT-13: Undo / redo strict composite equality at every step
# ==============================================================================


def test_at13_undo_redo_cycle_strict_equality(
    engine: EngineProtocol,
    codec: CodecProtocol,
    store: ProjectStoreProtocol,
    check_segment_metadata_fn: Any,
    document_controller_cls: Any,
    tmp_path: Path,
) -> None:
    """AT-13: replace -> undo -> redo -> undo yields strict composite equality at every step."""
    base_arr = unique_rgba(160, 120)
    base_png = tmp_path / "base_at13.png"
    codec.save_png(base_arr, base_png)
    base_canonical = codec.decode_image(base_png)
    base_sha = engine.raster_sha256(base_arr)

    rect = RectI(24, 18, 40, 30)
    replacement_arr = unique_rgba(40, 30) ^ np.uint8(0x3C)
    replacement_arr[..., 3] = 255
    rep_png = tmp_path / "rep_at13.png"
    codec.save_png(replacement_arr, rep_png)

    expected_replaced = engine.composite_patch(base_arr, replacement_arr, rect)
    replaced_sha = engine.raster_sha256(expected_replaced)
    assert replaced_sha != base_sha

    # 1. Verify via protocol workflow harness against real Engine/Codec/ProjectStore
    wf = _ProtocolWorkflowHarness(
        engine=engine,
        codec=codec,
        store=store,
        check_segment_metadata_fn=check_segment_metadata_fn,
        project_dir=tmp_path / "proj_at13",
        base_raster=base_canonical,
    )
    seg, _ = wf.add_and_export_rect(rect, name="undo_target")
    assert engine.rasters_equal(wf.composite, base_arr, mode="strict")

    decoded_rep, _ = wf.prepare_replace(seg.id, rep_png)
    wf.apply_replace(seg.id, decoded_rep, source_name="rep_at13.png")
    assert engine.rasters_equal(wf.composite, expected_replaced, mode="strict")
    assert engine.raster_sha256(wf.composite) == replaced_sha

    wf.undo()
    assert engine.rasters_equal(wf.composite, base_arr, mode="strict")
    assert engine.raster_sha256(wf.composite) == base_sha

    wf.redo()
    assert engine.rasters_equal(wf.composite, expected_replaced, mode="strict")
    assert engine.raster_sha256(wf.composite) == replaced_sha

    wf.undo()
    assert engine.rasters_equal(wf.composite, base_arr, mode="strict")
    assert engine.raster_sha256(wf.composite) == base_sha

    # 2. If DocumentController is present, run the exact same replace -> undo -> redo -> undo
    if document_controller_cls is not None:
        proj2 = tmp_path / "proj_at13_docctrl"
        proj2.mkdir(parents=True, exist_ok=True)
        ctrl = _instantiate_document_controller(
            document_controller_cls, engine, codec, store, proj2
        )
        open_sig = inspect.signature(ctrl.open_image)
        if "project_dir" in open_sig.parameters:
            ctrl.open_image(base_png, project_dir=proj2)
        else:
            ctrl.open_image(base_png)
        seg_or_id = ctrl.add_rect_segment(rect)
        seg_id = seg_or_id.id if hasattr(seg_or_id, "id") else str(seg_or_id)
        ctrl.export_segment(seg_id, out_path=proj2 / "piece.png")

        rep_raster, _ = ctrl.prepare_replace(seg_id, rep_png)
        apply_sig = inspect.signature(ctrl.apply_replace)
        if len(apply_sig.parameters) >= 3:
            ctrl.apply_replace(seg_id, rep_raster, "rep_at13.png")
        else:
            ctrl.apply_replace(seg_id, rep_raster)

        assert engine.rasters_equal(ctrl.composite_raster, expected_replaced, mode="strict")
        ctrl.undo()
        assert engine.rasters_equal(ctrl.composite_raster, base_arr, mode="strict")
        ctrl.redo()
        assert engine.rasters_equal(ctrl.composite_raster, expected_replaced, mode="strict")
        ctrl.undo()
        assert engine.rasters_equal(ctrl.composite_raster, base_arr, mode="strict")
