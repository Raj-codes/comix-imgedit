"""Executable Phase 3 [V1] Acceptance Test Suite (AT-08, AT-14, AT-15).

Exercises Phase 3 deterministic generators (`core.prng`, `core.generators`),
canonical `ownership_sha256` hashing (`core.hashing`), golden reproducibility
fixtures (`tests/acceptance/golden_hashes.json`), grid remainder / tile-grid
rules (Decisions A4 & A5), and §6.3 interactive/export/startup performance
budgets (`scripts.bench.run_benchmarks`).

Uses clean guarded imports so standalone runs xfail gracefully if `engine3`
has not landed `core.generators` / `golden_hashes.json` yet, and never fakes a pass.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from comix_imgedit.contracts import (
    ComixError,
    EngineProtocol,
    ErrorCode,
    RectI,
    SegmentKind,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
GOLDEN_HASHES_PATH = Path(__file__).resolve().parent / "golden_hashes.json"

# Canonical AT-08 reproducibility test cases
AT08_CANVAS_W = 512
AT08_CANVAS_H = 512
AT08_FIXED_SEED = 20261220
AT08_ALT_SEED = 20261221
AT08_BSP_TARGET_PIECES = 12
AT08_BSP_MIN_SIZE = 48
AT08_JIGSAW_ROWS = 4
AT08_JIGSAW_COLS = 4
AT08_JIGSAW_TAB_RATIO = 0.22


def _load_attr_or_xfail(module_name: str, attr_name: str) -> Any:
    """Guarded import helper: xfails cleanly only if a parallel Phase 3 module is not ready yet."""
    try:
        spec = importlib.util.find_spec(module_name)
    except (ModuleNotFoundError, ValueError):
        spec = None
    if spec is None:
        pytest.xfail(f"Phase 3 module '{module_name}' is not present yet.")
    try:
        mod = importlib.import_module(module_name)
    except Exception as exc:
        pytest.xfail(
            f"Phase 3 module '{module_name}' failed to import ({type(exc).__name__}: {exc})."
        )
    if not hasattr(mod, attr_name):
        pytest.xfail(f"'{module_name}.{attr_name}' is not exported yet.")
    return getattr(mod, attr_name)


def _canonical_geometry_payload(segments: list[Any], generator_spec: Any) -> str:
    """Serialize deterministic geometry & bbox list + generator_spec to canonical UTF-8 JSON."""
    payload = {
        "generator": generator_spec.to_dict(),
        "segments": [
            {
                "id": seg.id,
                "kind": seg.kind.value if hasattr(seg.kind, "value") else str(seg.kind),
                "bbox": seg.bbox.to_dict(),
                "area_px": int(seg.mask.area_px),
                "geometry": seg.geometry,
            }
            for seg in segments
        ],
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_utf8(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_at08_hashes() -> dict[str, dict[str, Any]]:
    """Compute canonical AT-08 digests for fixed-seed BSP and Jigsaw partitions.

    Used both by `test_at08_*` and when generating `tests/acceptance/golden_hashes.json`.
    """
    from comix_imgedit.core.generators import generate_bsp_rects, generate_jigsaw_grid
    from comix_imgedit.core.hashing import ownership_sha256

    own_bsp, id_bsp, segs_bsp, masks_bsp, spec_bsp = generate_bsp_rects(
        AT08_CANVAS_W,
        AT08_CANVAS_H,
        AT08_BSP_TARGET_PIECES,
        AT08_FIXED_SEED,
        min_size=AT08_BSP_MIN_SIZE,
    )
    geom_json_bsp = _canonical_geometry_payload(segs_bsp, spec_bsp)

    own_jig, id_jig, segs_jig, masks_jig, spec_jig = generate_jigsaw_grid(
        AT08_CANVAS_W,
        AT08_CANVAS_H,
        AT08_JIGSAW_ROWS,
        AT08_JIGSAW_COLS,
        AT08_FIXED_SEED,
        tab_ratio=AT08_JIGSAW_TAB_RATIO,
    )
    geom_json_jig = _canonical_geometry_payload(segs_jig, spec_jig)

    _ = (masks_bsp, masks_jig)
    return {
        "bsp_512x512_p12_min48_seed20261220": {
            "algorithm_version": spec_bsp.algorithm_version,
            "canvas": [AT08_CANVAS_W, AT08_CANVAS_H],
            "seed": AT08_FIXED_SEED,
            "piece_count": len(segs_bsp),
            "id_table": id_bsp,
            "ownership_sha256": ownership_sha256(own_bsp),
            "geometry_json_sha256": _sha256_utf8(geom_json_bsp),
        },
        "jigsaw_512x512_4x4_tab022_seed20261220": {
            "algorithm_version": spec_jig.algorithm_version,
            "canvas": [AT08_CANVAS_W, AT08_CANVAS_H],
            "seed": AT08_FIXED_SEED,
            "piece_count": len(segs_jig),
            "id_table": id_jig,
            "ownership_sha256": ownership_sha256(own_jig),
            "geometry_json_sha256": _sha256_utf8(geom_json_jig),
        },
    }


def _assert_full_partition_invariants(
    canvas_w: int,
    canvas_h: int,
    ownership: np.ndarray,
    id_table: dict[str, str],
    segments: list[Any],
    masks: dict[str, np.ndarray],
) -> None:
    """Verify full canvas coverage, zero gaps, zero overlaps, and ownership<->mask consistency."""
    assert ownership.shape == (canvas_h, canvas_w)
    assert ownership.dtype == np.uint16
    assert np.all(ownership > 0), "Expected every canvas pixel to be owned (zero gaps)"

    full_sum = np.zeros((canvas_h, canvas_w), dtype=np.int32)
    label_by_seg_id = {seg_id: int(lbl_str) for lbl_str, seg_id in id_table.items()}
    assert len(label_by_seg_id) == len(segments)

    for seg in segments:
        assert seg.kind == SegmentKind.PARTITION
        assert seg.export_rect == seg.bbox
        assert seg.id in masks
        crop_m = masks[seg.id]
        assert crop_m.shape == (seg.bbox.h, seg.bbox.w)
        assert crop_m.dtype == np.uint8
        assert set(np.unique(crop_m).tolist()).issubset({0, 255})

        m_bool = crop_m > 0
        area = int(np.count_nonzero(m_bool))
        assert area > 0
        assert seg.mask.area_px == area

        full_sum[seg.bbox.y : seg.bbox.y2, seg.bbox.x : seg.bbox.x2] += m_bool.astype(np.int32)

        lbl = label_by_seg_id[seg.id]
        own_bool = ownership[seg.bbox.y : seg.bbox.y2, seg.bbox.x : seg.bbox.x2] == lbl
        assert np.array_equal(own_bool, m_bool), (
            f"Segment {seg.id} cropped mask disagrees with ownership map label {lbl}"
        )

    assert np.all(full_sum == 1), (
        f"Partition masks must satisfy sum==1 everywhere; "
        f"min={int(full_sum.min())}, max={int(full_sum.max())}"
    )
    assert sum(int(s.mask.area_px) for s in segments) == canvas_w * canvas_h


# ==============================================================================
# AT-08: Fixed-seed reproducibility (BSP & Jigsaw: in-process, subprocess, golden)
# ==============================================================================


def test_at08_fixed_seed_reproducibility_inprocess_and_subprocess(
    engine: EngineProtocol,
) -> None:
    """AT-08 (a, b, diff-seed): BSP and Jigsaw generators with fixed seed produce identical
    geometry JSON and `ownership_sha256` across two in-process runs and a fresh subprocess
    restart (with randomized `PYTHONHASHSEED`), while a different seed produces a different hash.
    """
    _ = engine
    generate_bsp_rects = _load_attr_or_xfail(
        "comix_imgedit.core.generators", "generate_bsp_rects"
    )
    generate_jigsaw_grid = _load_attr_or_xfail(
        "comix_imgedit.core.generators", "generate_jigsaw_grid"
    )
    ownership_sha256 = _load_attr_or_xfail("comix_imgedit.core.hashing", "ownership_sha256")

    # (a) Two in-process runs for BSP & Jigsaw
    bsp_1 = generate_bsp_rects(
        AT08_CANVAS_W,
        AT08_CANVAS_H,
        AT08_BSP_TARGET_PIECES,
        AT08_FIXED_SEED,
        min_size=AT08_BSP_MIN_SIZE,
    )
    bsp_2 = generate_bsp_rects(
        AT08_CANVAS_W,
        AT08_CANVAS_H,
        AT08_BSP_TARGET_PIECES,
        AT08_FIXED_SEED,
        min_size=AT08_BSP_MIN_SIZE,
    )
    _assert_full_partition_invariants(AT08_CANVAS_W, AT08_CANVAS_H, *bsp_1[:4])

    bsp_own_sha_1 = ownership_sha256(bsp_1[0])
    bsp_own_sha_2 = ownership_sha256(bsp_2[0])
    bsp_geom_1 = _canonical_geometry_payload(bsp_1[2], bsp_1[4])
    bsp_geom_2 = _canonical_geometry_payload(bsp_2[2], bsp_2[4])
    assert bsp_own_sha_1 == bsp_own_sha_2
    assert bsp_geom_1 == bsp_geom_2

    jig_1 = generate_jigsaw_grid(
        AT08_CANVAS_W,
        AT08_CANVAS_H,
        AT08_JIGSAW_ROWS,
        AT08_JIGSAW_COLS,
        AT08_FIXED_SEED,
        tab_ratio=AT08_JIGSAW_TAB_RATIO,
    )
    jig_2 = generate_jigsaw_grid(
        AT08_CANVAS_W,
        AT08_CANVAS_H,
        AT08_JIGSAW_ROWS,
        AT08_JIGSAW_COLS,
        AT08_FIXED_SEED,
        tab_ratio=AT08_JIGSAW_TAB_RATIO,
    )
    _assert_full_partition_invariants(AT08_CANVAS_W, AT08_CANVAS_H, *jig_1[:4])

    jig_own_sha_1 = ownership_sha256(jig_1[0])
    jig_own_sha_2 = ownership_sha256(jig_2[0])
    jig_geom_1 = _canonical_geometry_payload(jig_1[2], jig_1[4])
    jig_geom_2 = _canonical_geometry_payload(jig_2[2], jig_2[4])
    assert jig_own_sha_1 == jig_own_sha_2
    assert jig_geom_1 == jig_geom_2

    # Different seed produces different geometry JSON and ownership_sha256
    bsp_alt = generate_bsp_rects(
        AT08_CANVAS_W,
        AT08_CANVAS_H,
        AT08_BSP_TARGET_PIECES,
        AT08_ALT_SEED,
        min_size=AT08_BSP_MIN_SIZE,
    )
    jig_alt = generate_jigsaw_grid(
        AT08_CANVAS_W,
        AT08_CANVAS_H,
        AT08_JIGSAW_ROWS,
        AT08_JIGSAW_COLS,
        AT08_ALT_SEED,
        tab_ratio=AT08_JIGSAW_TAB_RATIO,
    )
    assert ownership_sha256(bsp_alt[0]) != bsp_own_sha_1
    assert _canonical_geometry_payload(bsp_alt[2], bsp_alt[4]) != bsp_geom_1
    assert ownership_sha256(jig_alt[0]) != jig_own_sha_1
    assert _canonical_geometry_payload(jig_alt[2], jig_alt[4]) != jig_geom_1

    # (b) Fresh subprocess restart with distinct PYTHONHASHSEED
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = "314159265"
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{REPO_ROOT}{os.pathsep}{SRC_DIR}{os.pathsep}{existing_pp}"
        if existing_pp
        else f"{REPO_ROOT}{os.pathsep}{SRC_DIR}"
    )
    sub_code = (
        "import json; "
        "from tests.acceptance.test_phase3_at import compute_at08_hashes; "
        "print(json.dumps(compute_at08_hashes(), sort_keys=True))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", sub_code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    sub_hashes = json.loads(proc.stdout.strip())
    inproc_hashes = compute_at08_hashes()
    assert sub_hashes == inproc_hashes


def test_at08_matches_committed_golden_hashes() -> None:
    """AT-08 (c): Fixed-seed BSP and Jigsaw outputs match committed `golden_hashes.json`."""
    _load_attr_or_xfail("comix_imgedit.core.generators", "generate_bsp_rects")
    _load_attr_or_xfail("comix_imgedit.core.generators", "generate_jigsaw_grid")

    if not GOLDEN_HASHES_PATH.is_file():
        pytest.xfail(
            f"Golden fixture {GOLDEN_HASHES_PATH.name} not generated yet "
            "(waiting on engine3 core.generators)."
        )

    golden = json.loads(GOLDEN_HASHES_PATH.read_text(encoding="utf-8"))
    actual = compute_at08_hashes()

    for key, expected_entry in golden["cases"].items():
        assert key in actual, f"Missing golden case {key!r} in computed AT-08 hashes"
        act_entry = actual[key]
        assert act_entry["algorithm_version"] == expected_entry["algorithm_version"]
        assert act_entry["piece_count"] == expected_entry["piece_count"]
        assert act_entry["id_table"] == expected_entry["id_table"]
        assert act_entry["ownership_sha256"] == expected_entry["ownership_sha256"]
        assert act_entry["geometry_json_sha256"] == expected_entry["geometry_json_sha256"]


# ==============================================================================
# AT-14: Grid remainder & tile-grid remainder (Decisions A4 & A5)
# ==============================================================================


def test_at14_grid_rows_cols_1000x1000_3x3_exact_remainder() -> None:
    """AT-14 (Decision A4): `1000×1000` into `3×3` produces exact column widths `[334, 333, 333]`
    and row heights `[334, 333, 333]`, full coverage (`1,000,000` px), and zero overlaps.
    """
    generate_grid_rows_cols = _load_attr_or_xfail(
        "comix_imgedit.core.generators", "generate_grid_rows_cols"
    )

    ownership, id_table, segments, masks, spec = generate_grid_rows_cols(1000, 1000, 3, 3)
    assert len(segments) == 9
    assert spec.seed == 0 or isinstance(spec.seed, int)

    _assert_full_partition_invariants(1000, 1000, ownership, id_table, segments, masks)

    # Group 3x3 segments in row-major order (sorted by (y, x))
    ordered = sorted(segments, key=lambda s: (s.bbox.y, s.bbox.x))
    expected_spans = [334, 333, 333]
    expected_starts = [0, 334, 667]

    for r_idx in range(3):
        for c_idx in range(3):
            seg = ordered[r_idx * 3 + c_idx]
            assert seg.bbox == RectI(
                x=expected_starts[c_idx],
                y=expected_starts[r_idx],
                w=expected_spans[c_idx],
                h=expected_spans[r_idx],
            )
            assert seg.mask.area_px == expected_spans[c_idx] * expected_spans[r_idx]

    # Invalid grid rows/cols (> canvas dimension or <= 0) must raise E_INVALID_GEOMETRY
    for bad_r, bad_c in [(0, 3), (3, 0), (1001, 2), (2, 1001)]:
        with pytest.raises(ComixError) as exc_info:
            generate_grid_rows_cols(1000, 1000, bad_r, bad_c)
        assert exc_info.value.code is ErrorCode.E_INVALID_GEOMETRY


def test_at14_tile_grid_merge_remainder_false_and_true() -> None:
    """AT-14 (Decision A5): Tile-size grid on `1000×1000` with `300×300` tiles:
    - `merge_remainder=False` -> 4×4 tiles with widths & heights `[300, 300, 300, 100]`
    - `merge_remainder=True`  -> 3×3 tiles with widths & heights `[300, 300, 400]`
    Both modes yield full coverage and zero overlaps.
    """
    generate_grid_tiles = _load_attr_or_xfail(
        "comix_imgedit.core.generators", "generate_grid_tiles"
    )

    # 1. merge_remainder=False -> [300, 300, 300, 100]
    own_f, id_f, segs_f, masks_f, _spec_f = generate_grid_tiles(
        1000, 1000, 300, 300, merge_remainder=False
    )
    assert len(segs_f) == 16
    _assert_full_partition_invariants(1000, 1000, own_f, id_f, segs_f, masks_f)

    ordered_f = sorted(segs_f, key=lambda s: (s.bbox.y, s.bbox.x))
    spans_f = [300, 300, 300, 100]
    starts_f = [0, 300, 600, 900]
    for r_idx in range(4):
        for c_idx in range(4):
            seg = ordered_f[r_idx * 4 + c_idx]
            assert seg.bbox == RectI(
                x=starts_f[c_idx],
                y=starts_f[r_idx],
                w=spans_f[c_idx],
                h=spans_f[r_idx],
            )

    # 2. merge_remainder=True -> [300, 300, 400]
    own_t, id_t, segs_t, masks_t, _spec_t = generate_grid_tiles(
        1000, 1000, 300, 300, merge_remainder=True
    )
    assert len(segs_t) == 9
    _assert_full_partition_invariants(1000, 1000, own_t, id_t, segs_t, masks_t)

    ordered_t = sorted(segs_t, key=lambda s: (s.bbox.y, s.bbox.x))
    spans_t = [300, 300, 400]
    starts_t = [0, 300, 600]
    for r_idx in range(3):
        for c_idx in range(3):
            seg = ordered_t[r_idx * 3 + c_idx]
            assert seg.bbox == RectI(
                x=starts_t[c_idx],
                y=starts_t[r_idx],
                w=spans_t[c_idx],
                h=spans_t[r_idx],
            )


# ==============================================================================
# AT-15: §6.3 Performance budgets
# ==============================================================================


def test_at15_all_section_6_3_performance_budgets_met() -> None:
    """AT-15: Calls `scripts.bench.run_benchmarks()` and asserts every §6.3 budget passes."""
    from scripts.bench import format_markdown_table, run_benchmarks

    results = run_benchmarks()
    expected_keys = {
        "repaint_1080p_p95_ms",
        "repaint_8k_p95_ms",
        "selection_drag_1080p_p95_ms",
        "selection_drag_8k_p95_ms",
        "patch_composite_1080p_p95_ms",
        "patch_composite_8k_p95_ms",
        "open_replace_review_1080p_p95_ms",
        "open_replace_review_8k_p95_ms",
        "export_png_1080x1920_async_s",
        "cold_start_s",
    }
    assert expected_keys.issubset(set(results.keys()))

    failed = {k: v for k, v in results.items() if not v.get("passed", False)}
    assert not failed, (
        "One or more §6.3 performance budgets failed:\n" + format_markdown_table(results)
    )
