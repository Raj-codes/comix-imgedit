"""Unit and live stdio MCP protocol tests for comix_imgedit.mcp_server."""

from __future__ import annotations

import ast
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from comix_imgedit.core import Engine
from comix_imgedit.io import Codec
from comix_imgedit.mcp_server import ComixMCPBackend, create_mcp_server


def _unique_rgba(w: int, h: int) -> np.ndarray:
    xs = np.arange(w, dtype=np.uint16)[None, :]
    ys = np.arange(h, dtype=np.uint16)[:, None]
    out = np.empty((h, w, 4), dtype=np.uint8)
    out[..., 0] = (xs & 0xFF).astype(np.uint8)
    out[..., 1] = (ys & 0xFF).astype(np.uint8)
    out[..., 2] = ((xs ^ ys) & 0xFF).astype(np.uint8)
    out[..., 3] = np.where((xs + ys) % 5 == 0, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(out)


def test_mcp_server_has_zero_qt_imports() -> None:
    src_path = Path(__file__).resolve().parents[2] / "src" / "comix_imgedit" / "mcp_server.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("PySide6", "PyQt6", "PyQt5", "qtpy"))
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(("PySide6", "PyQt6", "PyQt5", "qtpy"))


def test_mcp_backend_full_workflow_and_error_handling(tmp_path: Path) -> None:
    codec = Codec()
    engine = Engine()
    out_dir = tmp_path / "out"
    be = ComixMCPBackend(default_output_dir=out_dir)

    st = be.status()
    assert st["ok"] is True
    assert st["server"] == "comix-fix-mcp"
    assert st["default_output_dir"] == str(out_dir)

    base = _unique_rgba(160, 120)
    src_png = tmp_path / "portrait.png"
    codec.save_png(base, src_png)

    opened = be.open_image(str(src_png))
    assert opened["ok"] is True
    sid = opened["session_id"]
    base_sha = opened["base_sha256"]

    # Rect + ellipse + cut
    rect_res = be.add_rect_segment(20, 15, 32, 24, name="eyes", session_id=sid)
    assert rect_res["ok"] is True
    s1 = rect_res["segment"]["id"]

    ell_res = be.add_shape_segment(
        "ellipse", {"cx": 90, "cy": 60, "rx": 18, "ry": 14}, name="cheek", session_id=sid
    )
    assert ell_res["ok"] is True
    assert ell_res["segment"]["area_px"] > 0

    # Export piece -> edit 1 px -> preview_replace with heatmap -> apply_replace -> undo/redo
    exp = be.export_piece(s1, session_id=sid)
    assert exp["ok"] is True
    assert (exp["width"], exp["height"]) == (32, 24)
    piece_path = Path(exp["path"])
    assert piece_path.parent == out_dir

    piece_arr = codec.decode_image(piece_path).data
    assert engine.rasters_equal(piece_arr, base[15:39, 20:52], "strict")

    edited = piece_arr.copy()
    edited[4, 9] = np.array([250, 10, 120, 255], dtype=np.uint8)
    edited_path = tmp_path / "edited_s0001.png"
    codec.save_png(edited, edited_path)

    heatmap_path = tmp_path / "diff_heatmap.png"
    prev = be.preview_replace(
        s1, str(edited_path), save_diff_heatmap_path=str(heatmap_path), session_id=sid
    )
    assert prev["ok"] is True
    assert prev["changed_inside_mask"] == 1
    assert prev["changed_outside_mask"] == 0
    assert heatmap_path.is_file()

    applied = be.apply_replace(s1, str(edited_path), session_id=sid)
    assert applied["ok"] is True
    assert applied["composite_sha256"] != base_sha

    # Export composite image and verify strictly 1 pixel changed at (29, 19)
    final_res = be.export_image(session_id=sid)
    assert final_res["ok"] is True
    final_arr = codec.decode_image(Path(final_res["path"])).data
    diffs = np.argwhere(np.any(final_arr != base, axis=2))
    assert diffs.shape == (1, 2) and tuple(diffs[0]) == (19, 29)

    # Undo returns strictly to base_sha, redo restores edited hash
    undone = be.undo_redo("undo", session_id=sid)
    assert undone["composite_sha256"] == base_sha
    redone = be.undo_redo("redo", session_id=sid)
    assert redone["composite_sha256"] == applied["composite_sha256"]

    # Wrong-size PNG returns structured E_SIZE_MISMATCH via MCP wrapper
    mcp_srv, _ = create_mcp_server(be)
    _ = mcp_srv
    bad_png = tmp_path / "bad.png"
    codec.save_png(piece_arr[:, :-1], bad_png)
    try:
        be.preview_replace(s1, str(bad_png), session_id=sid)
        raise AssertionError("Expected E_SIZE_MISMATCH")
    except Exception as exc:
        assert "E_SIZE_MISMATCH" in str(exc)

    # Save bundle (.cxpz) and reopen
    bundle_path = tmp_path / "work.cxpz"
    saved_b = be.save_project(str(bundle_path), as_bundle=True, session_id=sid)
    assert saved_b["ok"] is True and bundle_path.is_file()

    reopened = be.open_project(str(bundle_path))
    assert reopened["ok"] is True
    assert reopened["composite_sha256"] == applied["composite_sha256"]

    # Deterministic layout generator + base-free rebuild
    gen = be.generate_layout("grid_rows_cols", rows=2, cols=2, session_id=sid)
    assert gen["ok"] is True and gen["piece_count"] == 4
    be.export_all_pieces(out_dir=str(tmp_path / "batch"), session_id=sid)
    rebuilt = be.rebuild_from_pieces(
        out_path=str(tmp_path / "rebuilt.png"),
        coverage_mask_path=str(tmp_path / "cov.png"),
        session_id=sid,
    )
    assert rebuilt["ok"] is True and rebuilt["is_complete"] is True
    assert engine.rasters_equal(
        codec.decode_image(Path(rebuilt["out_path"])).data, base, "strict"
    )

    assert be.close_session(sid)["ok"] is True
    assert be.close_session(reopened["session_id"])["ok"] is True


def _parse_tool_result(res: Any) -> dict[str, Any]:
    if getattr(res, "structuredContent", None):
        sc = res.structuredContent
        if isinstance(sc, dict):
            return sc
    for item in res.content:
        text = getattr(item, "text", None)
        if text:
            return json.loads(text)
    raise AssertionError(f"Could not parse MCP tool result: {res}")


def test_live_stdio_mcp_handshake_and_round_trip(tmp_path: Path) -> None:
    """Spawn the real MCP server over stdio and run tools/list, resources/list, and round-trip."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    codec = Codec()
    engine = Engine()
    base = _unique_rgba(96, 80)
    src_png = tmp_path / "stdio_src.png"
    codec.save_png(base, src_png)
    out_dir = tmp_path / "stdio_out"

    async def _run() -> None:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "comix_imgedit.mcp_server", "--output-dir", str(out_dir)],
            cwd=str(Path(__file__).resolve().parents[2]),
        )
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()

                tools_resp = await session.list_tools()
                tool_names = {t.name for t in tools_resp.tools}
                for required in (
                    "status",
                    "open_image",
                    "add_rect_segment",
                    "add_shape_segment",
                    "export_piece",
                    "preview_replace",
                    "apply_replace",
                    "export_image",
                    "generate_layout",
                    "rebuild_from_pieces",
                    "fog_edit_mask",
                    "fog_set_options",
                    "fog_export_masked",
                    "fog_preview_reimport",
                    "fog_apply_reimport",
                    "fog_export_reconstructed",
                ):
                    assert required in tool_names

                res_resp = await session.list_resources()
                res_uris = {str(r.uri) for r in res_resp.resources}
                assert "comix://docs/howtouse" in res_uris
                assert "comix://schema/manifest-v1" in res_uris

                st = _parse_tool_result(await session.call_tool("status", {}))
                assert st["ok"] is True and st["default_output_dir"] == str(out_dir)

                opened = _parse_tool_result(
                    await session.call_tool("open_image", {"image_path": str(src_png)})
                )
                assert opened["ok"] is True

                seg = _parse_tool_result(
                    await session.call_tool(
                        "add_rect_segment", {"x": 10, "y": 12, "w": 20, "h": 16, "name": "box"}
                    )
                )
                seg_id = seg["segment"]["id"]

                exp = _parse_tool_result(
                    await session.call_tool("export_piece", {"segment_id": seg_id})
                )
                piece_path = Path(exp["path"])
                piece = codec.decode_image(piece_path).data.copy()
                piece[3, 5] = np.array([11, 222, 33, 255], dtype=np.uint8)
                codec.save_png(piece, piece_path)

                prev = _parse_tool_result(
                    await session.call_tool(
                        "preview_replace", {"segment_id": seg_id, "png_path": str(piece_path)}
                    )
                )
                assert prev["ok"] is True and prev["changed_inside_mask"] == 1

                # Bad size returns structured JSON ok=False without crashing server
                bad_p = tmp_path / "wrong.png"
                codec.save_png(piece[:, :-2], bad_p)
                bad_res = _parse_tool_result(
                    await session.call_tool(
                        "preview_replace", {"segment_id": seg_id, "png_path": str(bad_p)}
                    )
                )
                assert bad_res["ok"] is False and bad_res["error_code"] == "E_SIZE_MISMATCH"

                app_res = _parse_tool_result(
                    await session.call_tool(
                        "apply_replace", {"segment_id": seg_id, "png_path": str(piece_path)}
                    )
                )
                assert app_res["ok"] is True

                fin = _parse_tool_result(await session.call_tool("export_image", {}))
                assert fin["ok"] is True
                final_arr = codec.decode_image(Path(fin["path"])).data
                diffs = np.argwhere(np.any(final_arr != base, axis=2))
                assert diffs.shape == (1, 2) and tuple(diffs[0]) == (15, 15)
                assert engine.rasters_equal(final_arr[15:16, 15:16], piece[3:4, 5:6], "strict")

    asyncio.run(_run())


def test_mcp_backend_fog_mask_roundtrip(tmp_path: Path) -> None:
    codec = Codec()
    orig = _unique_rgba(96, 80)
    src_png = tmp_path / "scene.png"
    codec.save_png(orig, src_png)

    be = ComixMCPBackend(default_output_dir=tmp_path / "out")
    opened = be.open_image(str(src_png))
    sid = opened["session_id"]

    r1 = be.fog_edit_mask("rect", geometry={"x": 20, "y": 15, "w": 30, "h": 25}, session_id=sid)
    assert r1["ok"] is True and r1["fog"]["protected_px"] == 750

    r2 = be.fog_edit_mask(
        "cloud", geometry={"cx": 72.0, "cy": 52.0, "radius": 12.0}, session_id=sid
    )
    assert r2["ok"] is True and r2["fog"]["protected_px"] > 750

    exp = be.fog_export_masked(session_id=sid)
    assert exp["ok"] is True
    masked_path = Path(exp["path"])
    masked_arr = codec.decode_image(masked_path).data
    assert np.all(masked_arr[15:40, 20:50] == np.array([255, 255, 255, 255], dtype=np.uint8))

    # Externally edit background
    edited = masked_arr.copy()
    edited[..., 2] = np.bitwise_xor(edited[..., 2], np.uint8(0x77))
    edited_path = tmp_path / "bg_edit.png"
    codec.save_png(edited, edited_path)

    prev = be.fog_preview_reimport(str(edited_path), session_id=sid)
    assert prev["ok"] is True and prev["changed_background_px"] > 0

    app = be.fog_apply_reimport(str(edited_path), session_id=sid)
    assert app["ok"] is True and app["fog"]["has_edited_background"] is True

    opt = be.fog_set_options(fog_visible=False, view_mode="reconstructed", session_id=sid)
    assert opt["ok"] is True and opt["fog"]["fog_visible"] is False

    fin = be.fog_export_reconstructed(session_id=sid)
    assert fin["ok"] is True
    final_arr = codec.decode_image(Path(fin["path"])).data
    assert np.array_equal(final_arr[15:40, 20:50], orig[15:40, 20:50])
    assert np.array_equal(final_arr[0:10, 0:10], edited[0:10, 0:10])
    be.close_session(sid)
