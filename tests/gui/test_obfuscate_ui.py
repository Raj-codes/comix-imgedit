"""GUI tests for the Obfuscate / Reverse (Transform & Scramble) tab."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QSettings

from comix_imgedit.contracts import ErrorCode
from comix_imgedit.core import (
    ChannelPermutation,
    ColorSwitchMode,
    Engine,
    ObfuscateConfig,
    forward_obfuscate,
    reverse_obfuscate,
)
from comix_imgedit.io import Codec, ProjectStore
from comix_imgedit.ui.main_window import (
    _SETTINGS_APP,
    _SETTINGS_KEY_OBFUSCATE_RECIPE,
    _SETTINGS_ORG,
    MainWindow,
)


@pytest.fixture(autouse=True)
def _isolate_obfuscate_qsettings():
    settings = QSettings(_SETTINGS_ORG, _SETTINGS_APP)
    prev = settings.value(_SETTINGS_KEY_OBFUSCATE_RECIPE, None)
    settings.remove(_SETTINGS_KEY_OBFUSCATE_RECIPE)
    try:
        yield
    finally:
        if prev is None:
            settings.remove(_SETTINGS_KEY_OBFUSCATE_RECIPE)
        else:
            settings.setValue(_SETTINGS_KEY_OBFUSCATE_RECIPE, prev)


def _write_test_canvas(path: Path, w: int = 120, h: int = 80) -> np.ndarray:
    xs = np.arange(w, dtype=np.uint16)[None, :]
    ys = np.arange(h, dtype=np.uint16)[:, None]
    arr = np.empty((h, w, 4), dtype=np.uint8)
    arr[..., 0] = ((xs * 3 + 15) & 0xFF).astype(np.uint8)
    arr[..., 1] = ((ys * 5 + 40) & 0xFF).astype(np.uint8)
    arr[..., 2] = (((xs ^ ys) * 7 + 90) & 0xFF).astype(np.uint8)
    arr[..., 3] = 255
    # Add transparent & semi-transparent pixels with explicit RGB to check alpha integrity
    arr[0:10, 0:10] = [11, 22, 33, 0]
    arr[10:20, 10:20, 3] = 128
    Codec().save_png(arr, path)
    return arr


def test_obfuscate_tab_external_krita_roundtrip_and_reverse_any_image(
    qtbot, tmp_path: Path
) -> None:
    base_path = tmp_path / "portrait.png"
    base_arr = _write_test_canvas(base_path, 120, 80)
    codec = Codec()

    win = MainWindow(
        engine=Engine(),
        codec=Codec(),
        store=ProjectStore(),
        output_dir=tmp_path / "out",
    )
    qtbot.addWidget(win)
    win.show()
    assert win.open_image_path(base_path)

    # Switch to Obfuscate / Reverse tab
    assert not win.mode_obfuscate_btn.icon().isNull()
    win.mode_obfuscate_btn.click()
    assert win.workspace_mode == "obfuscate"

    tab = win.obfuscate_tab
    # Defaults: Forward, Vertical flip ON, Horizontal flip OFF, GBR permutation
    assert tab.direction == "forward"
    assert tab.flip_v_check.isChecked() is True
    assert tab.flip_h_check.isChecked() is False
    cfg = tab.current_config()
    assert cfg.channel_perm == ChannelPermutation.GBR
    assert tab.output_raster is not None
    assert np.array_equal(tab.output_raster, forward_obfuscate(base_arr, cfg))

    # 1. Export obfuscated lossless PNG
    obf_path = tmp_path / "portrait_obfuscated.png"
    assert win.export_obfuscate_png_to(obf_path) == obf_path
    obf_decoded = codec.decode_image(obf_path).data
    assert obf_decoded.shape == base_arr.shape
    assert np.array_equal(obf_decoded, forward_obfuscate(base_arr, cfg))

    # 2. Simulate external Krita sketching on the obfuscated image (paint a known pixel at (5, 3))
    edited_obf = obf_decoded.copy()
    # In GBR space, (R', G', B') = (20, 30, 10) reverses via BRG to original RGB (10, 20, 30)
    edited_obf[3, 5] = [20, 30, 10, 255]
    krita_out = tmp_path / "krita_sketched.png"
    codec.save_png(edited_obf, krita_out)

    # 3. Switch to Reverse (Restore) mode and load the NEW external Krita image (not the original)
    tab.reverse_btn.click()
    assert tab.direction == "reverse"
    assert "REVERSE" in tab.active_recipe_banner.text()
    assert win.load_obfuscate_external_image(krita_out) is True
    assert tab.input_source == "external"

    restored_path = tmp_path / "portrait_restored.png"
    assert win.export_obfuscate_png_to(restored_path) == restored_path
    restored = codec.decode_image(restored_path).data
    assert restored.shape == base_arr.shape

    # Untouched pixels are strictly bit-identical to original (including alpha & RGB under alpha 0)
    expected_restored = base_arr.copy()
    # Vertical flip maps y=3 back to y=80-1-3=76, x=5 unchanged; BRG maps (20,30,10) -> (10,20,30)
    expected_restored[76, 5] = [10, 20, 30, 255]
    assert np.array_equal(restored, expected_restored)


def test_obfuscate_apply_to_main_canvas_undo_redo_and_presets(
    qtbot, tmp_path: Path
) -> None:
    base_path = tmp_path / "scene.png"
    base_arr = _write_test_canvas(base_path, 100, 70)
    engine = Engine()

    win = MainWindow(
        engine=engine,
        codec=Codec(),
        store=ProjectStore(),
        output_dir=tmp_path / "out",
    )
    qtbot.addWidget(win)
    win.show()
    assert win.open_image_path(base_path)
    win.set_workspace_mode("obfuscate")

    tab = win.obfuscate_tab
    # Configure Seeded XOR + Bit-Rotation with custom keys + both flips
    custom_cfg = ObfuscateConfig(
        flip_vertical=True,
        flip_horizontal=True,
        color_mode=ColorSwitchMode.SEEDED_XOR,
        channel_perm=ChannelPermutation.BRG,
        seed=5555,
        custom_xor_rgb=(0x33, 0x77, 0xAA),
        custom_bit_rot=(2, 4, 1),
    )
    tab.apply_config(custom_cfg)
    assert tab.current_config() == custom_cfg

    # Save & reload JSON preset
    preset_path = tmp_path / "my_recipe.json"
    assert win.save_obfuscate_preset_to(preset_path) == preset_path
    tab.apply_config(ObfuscateConfig())  # reset to default
    assert tab.current_config() != custom_cfg
    assert win.load_obfuscate_preset_from(preset_path) is True
    assert tab.current_config() == custom_cfg

    # Apply Forward to main canvas -> undoable!
    assert win.apply_obfuscate_to_main_canvas() is True
    fwd_expected = forward_obfuscate(base_arr, custom_cfg)
    assert engine.rasters_equal(win.controller.composite_raster, fwd_expected, "strict")

    # Ctrl+Z undoes back to exact original
    assert win.perform_undo() is True
    assert engine.rasters_equal(win.controller.composite_raster, base_arr, "strict")

    # Ctrl+Shift+Z redoes back to obfuscated
    assert win.perform_redo() is True
    assert engine.rasters_equal(win.controller.composite_raster, fwd_expected, "strict")

    # Switch to Reverse and Apply to main canvas -> exact original restored!
    tab.set_direction("reverse")
    assert win.apply_obfuscate_to_main_canvas() is True
    assert engine.rasters_equal(win.controller.composite_raster, base_arr, "strict")

    # Reverse on an external image of DIFFERENT size: export works, Apply to Main Canvas rejects
    other_path = tmp_path / "different_size.png"
    other_arr = _write_test_canvas(other_path, 60, 40)
    assert win.load_obfuscate_external_image(other_path) is True
    out_other = tmp_path / "different_size_rev.png"
    assert win.export_obfuscate_png_to(out_other) == out_other
    assert np.array_equal(
        Codec().decode_image(out_other).data,
        reverse_obfuscate(other_arr, custom_cfg),
    )
    assert win.apply_obfuscate_to_main_canvas() is False
    assert win.error_banner.error_code == ErrorCode.E_SIZE_MISMATCH
