"""Unit tests for lossless, reversible Obfuscate / Reverse transform core."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from comix_imgedit.contracts import ComixError, ErrorCode
from comix_imgedit.core.obfuscate import (
    ChannelPermutation,
    ColorSwitchMode,
    ObfuscateConfig,
    forward_obfuscate,
    inverse_channel_permutation,
    load_obfuscate_preset,
    reverse_obfuscate,
    save_obfuscate_preset,
)


def _make_unique_rgba(w: int = 47, h: int = 31) -> np.ndarray:
    """Non-square image encoding (x, y) uniquely with varied alpha & nonzero RGB under alpha 0."""
    xs = np.arange(w, dtype=np.uint16)[None, :]
    ys = np.arange(h, dtype=np.uint16)[:, None]
    arr = np.empty((h, w, 4), dtype=np.uint8)
    arr[..., 0] = ((xs * 5 + ys * 3 + 17) & 0xFF).astype(np.uint8)
    arr[..., 1] = ((xs * 7 + ys * 11 + 43) & 0xFF).astype(np.uint8)
    arr[..., 2] = (((xs ^ ys) * 13 + 91) & 0xFF).astype(np.uint8)
    alphas = np.array([0, 1, 127, 254, 255], dtype=np.uint8)
    arr[..., 3] = alphas[(xs + ys) % len(alphas)]
    # Guarantee explicit nonzero RGB under alpha == 0
    arr[0, 0] = [12, 34, 56, 0]
    arr[-1, -1] = [201, 102, 53, 127]
    return arr


def test_gbr_and_brg_exact_channel_math_and_alpha_preservation() -> None:
    img = np.array(
        [
            [[10, 20, 30, 0], [40, 50, 60, 128]],
            [[70, 80, 90, 255], [100, 110, 120, 64]],
        ],
        dtype=np.uint8,
    )
    # Default config: Vertical flip + GBR: (R,G,B) -> (G,B,R)
    cfg = ObfuscateConfig()
    assert cfg.flip_vertical is True
    assert cfg.flip_horizontal is False
    assert cfg.channel_perm == ChannelPermutation.GBR
    assert inverse_channel_permutation(ChannelPermutation.GBR) == ChannelPermutation.BRG

    fwd = forward_obfuscate(img, cfg)
    assert fwd.shape == img.shape
    # Row 0 of fwd comes from row 1 of img (vertical flip), with (R,G,B)->(G,B,R) and alpha intact
    assert tuple(fwd[0, 0]) == (80, 90, 70, 255)
    assert tuple(fwd[0, 1]) == (110, 120, 100, 64)
    assert tuple(fwd[1, 0]) == (20, 30, 10, 0)
    assert tuple(fwd[1, 1]) == (50, 60, 40, 128)

    rev = reverse_obfuscate(fwd, cfg)
    assert np.array_equal(rev, img)


@pytest.mark.parametrize("perm", list(ChannelPermutation))
@pytest.mark.parametrize("flip_v", [False, True])
@pytest.mark.parametrize("flip_h", [False, True])
def test_roundtrip_all_permutations_and_flips_rgba_and_rgb(
    perm: ChannelPermutation, flip_v: bool, flip_h: bool
) -> None:
    rgba = _make_unique_rgba(37, 29)
    rgb = rgba[..., :3].copy()
    cfg = ObfuscateConfig(
        flip_vertical=flip_v,
        flip_horizontal=flip_h,
        color_mode=ColorSwitchMode.CHANNEL_PERMUTATION,
        channel_perm=perm,
    )

    # RGBA exact round-trip + alpha spatially flipped only
    fwd_rgba = forward_obfuscate(rgba, cfg)
    assert fwd_rgba.shape == rgba.shape
    expected_alpha = rgba[..., 3]
    if flip_v:
        expected_alpha = expected_alpha[::-1, :]
    if flip_h:
        expected_alpha = expected_alpha[:, ::-1]
    assert np.array_equal(fwd_rgba[..., 3], expected_alpha)
    assert np.array_equal(reverse_obfuscate(fwd_rgba, cfg), rgba)

    # RGB (3-channel) exact round-trip
    fwd_rgb = forward_obfuscate(rgb, cfg)
    assert fwd_rgb.shape == rgb.shape
    assert np.array_equal(reverse_obfuscate(fwd_rgb, cfg), rgb)


@pytest.mark.parametrize(
    "cfg",
    [
        ObfuscateConfig(
            flip_vertical=True,
            flip_horizontal=False,
            color_mode=ColorSwitchMode.SEEDED_COLOR_SHIFT,
            channel_perm=ChannelPermutation.GBR,
            seed=20261231,
        ),
        ObfuscateConfig(
            flip_vertical=True,
            flip_horizontal=True,
            color_mode=ColorSwitchMode.SEEDED_XOR,
            channel_perm=ChannelPermutation.GBR,
            seed=42,
        ),
        ObfuscateConfig(
            flip_vertical=False,
            flip_horizontal=True,
            color_mode=ColorSwitchMode.SEEDED_XOR,
            channel_perm=ChannelPermutation.BRG,
            seed=999,
            custom_xor_rgb=(0x5A, 0xC3, 0x0F),
            custom_bit_rot=(3, 5, 7),
        ),
        ObfuscateConfig(
            flip_vertical=True,
            flip_horizontal=False,
            color_mode=ColorSwitchMode.SEEDED_LUT,
            channel_perm=ChannelPermutation.BGR,
            seed=1234567,
        ),
    ],
)
def test_roundtrip_seeded_xor_and_lut_rgba_and_rgb(cfg: ObfuscateConfig) -> None:
    rgba = _make_unique_rgba(41, 27)
    rgb = rgba[..., :3].copy()

    fwd_rgba = forward_obfuscate(rgba, cfg)
    assert fwd_rgba.shape == rgba.shape
    assert not np.array_equal(fwd_rgba[..., :3], rgba[..., :3])
    # Alpha values strictly preserved (spatially flipped only)
    expected_alpha = rgba[..., 3]
    if cfg.flip_vertical:
        expected_alpha = expected_alpha[::-1, :]
    if cfg.flip_horizontal:
        expected_alpha = expected_alpha[:, ::-1]
    assert np.array_equal(fwd_rgba[..., 3], expected_alpha)
    assert np.array_equal(reverse_obfuscate(fwd_rgba, cfg), rgba)

    # RGB (3-channel) exact round-trip
    fwd_rgb = forward_obfuscate(rgb, cfg)
    assert fwd_rgb.shape == rgb.shape
    assert np.array_equal(reverse_obfuscate(fwd_rgb, cfg), rgb)


def test_seeded_modes_are_deterministic_and_seed_sensitive() -> None:
    rgba = _make_unique_rgba(24, 20)
    cfg_a1 = ObfuscateConfig(color_mode=ColorSwitchMode.SEEDED_LUT, seed=777)
    cfg_a2 = ObfuscateConfig(color_mode=ColorSwitchMode.SEEDED_LUT, seed=777)
    cfg_b = ObfuscateConfig(color_mode=ColorSwitchMode.SEEDED_LUT, seed=778)

    out_a1 = forward_obfuscate(rgba, cfg_a1)
    out_a2 = forward_obfuscate(rgba, cfg_a2)
    out_b = forward_obfuscate(rgba, cfg_b)

    assert np.array_equal(out_a1, out_a2)
    assert not np.array_equal(out_a1, out_b)


def test_recipe_code_and_json_preset_roundtrip(tmp_path: Path) -> None:
    configs = [
        ObfuscateConfig(),
        ObfuscateConfig(
            flip_vertical=False,
            flip_horizontal=True,
            color_mode=ColorSwitchMode.CHANNEL_PERMUTATION,
            channel_perm=ChannelPermutation.BRG,
        ),
        ObfuscateConfig(
            flip_vertical=True,
            flip_horizontal=True,
            color_mode=ColorSwitchMode.SEEDED_XOR,
            channel_perm=ChannelPermutation.GRB,
            seed=2026,
        ),
        ObfuscateConfig(
            flip_vertical=True,
            flip_horizontal=False,
            color_mode=ColorSwitchMode.SEEDED_XOR,
            channel_perm=ChannelPermutation.RBG,
            seed=10,
            custom_xor_rgb=(15, 128, 255),
            custom_bit_rot=(2, 4, 6),
        ),
        ObfuscateConfig(
            flip_vertical=False,
            flip_horizontal=False,
            color_mode=ColorSwitchMode.SEEDED_LUT,
            channel_perm=ChannelPermutation.BGR,
            seed=998877,
        ),
        ObfuscateConfig(
            flip_vertical=True,
            flip_horizontal=False,
            color_mode=ColorSwitchMode.SEEDED_COLOR_SHIFT,
            channel_perm=ChannelPermutation.GBR,
            seed=424242,
        ),
    ]
    for idx, cfg in enumerate(configs):
        code = cfg.to_recipe_code()
        parsed = ObfuscateConfig.from_recipe_code(code)
        assert parsed == cfg

        preset_file = tmp_path / f"preset_{idx}.json"
        save_obfuscate_preset(cfg, preset_file)
        loaded = load_obfuscate_preset(preset_file)
        assert loaded == cfg

    with pytest.raises(ComixError) as exc:
        ObfuscateConfig.from_recipe_code("BAD_PREFIX:V1:H0:PERM:GBR")
    assert exc.value.code == ErrorCode.E_INVALID_GEOMETRY


def test_full_color_randomize_remaps_white_black_and_greys_to_chromatic_colors() -> None:
    neutrals = np.array(
        [[[0, 0, 0, 255], [64, 64, 64, 255], [128, 128, 128, 128], [255, 255, 255, 0]]],
        dtype=np.uint8,
    )
    for seed in (0, 1, 42, 20261231, 999999):
        cfg = ObfuscateConfig(
            flip_vertical=False,
            flip_horizontal=False,
            color_mode=ColorSwitchMode.SEEDED_COLOR_SHIFT,
            channel_perm=ChannelPermutation.GBR,
            seed=seed,
        )
        fwd = forward_obfuscate(neutrals, cfg)
        # Every neutral (black, dark grey, mid grey, white) must become non-grey (R,G,B not equal)
        for px in fwd[0]:
            assert not (px[0] == px[1] == px[2]), f"Neutral stayed grey for seed={seed}: {px}"
        # Alpha strictly preserved
        assert np.array_equal(fwd[..., 3], neutrals[..., 3])
        # Exact round-trip identity
        assert np.array_equal(reverse_obfuscate(fwd, cfg), neutrals)
