"""Lossless, mathematically reversible image flip and color-channel obfuscation engine.

Pure Python + NumPy only: zero Qt imports, zero interpolation, zero resizing,
and exact bit-for-bit round-trip identity (``reverse(forward(img, cfg), cfg) == img``)
for both RGB (H, W, 3) and RGBA (H, W, 4) uint8 images. Alpha values are never
color-permuted or modified — only spatially flipped alongside RGB.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np

from comix_imgedit.contracts import ComixError, ErrorCode
from comix_imgedit.core.prng import SplitMix64

OBFUSCATE_SCHEMA_VERSION = 1
OBFUSCATE_ALGORITHM_VERSION = "obfuscate_v1"
RECIPE_PREFIX = "CXOBF1"


class ColorSwitchMode(StrEnum):
    """Lossless, bijective RGB color switching modes."""

    CHANNEL_PERMUTATION = "channel_permutation"
    SEEDED_COLOR_SHIFT = "seeded_color_shift"
    SEEDED_XOR = "seeded_xor"
    SEEDED_LUT = "seeded_lut"


class ChannelPermutation(StrEnum):
    """All 6 exact RGB channel permutations."""

    GBR = "GBR"  # Forward: (R, G, B) -> (G, B, R)  | Inverse: BRG
    BRG = "BRG"  # Forward: (R, G, B) -> (B, R, G)  | Inverse: GBR
    GRB = "GRB"  # Forward: (R, G, B) -> (G, R, B)  | Self-inverse
    RBG = "RBG"  # Forward: (R, G, B) -> (R, B, G)  | Self-inverse
    BGR = "BGR"  # Forward: (R, G, B) -> (B, G, R)  | Self-inverse
    RGB = "RGB"  # Identity: (R, G, B) -> (R, G, B) | Self-inverse


_PERM_FORWARD_IDX: dict[ChannelPermutation, tuple[int, int, int]] = {
    ChannelPermutation.GBR: (1, 2, 0),
    ChannelPermutation.BRG: (2, 0, 1),
    ChannelPermutation.GRB: (1, 0, 2),
    ChannelPermutation.RBG: (0, 2, 1),
    ChannelPermutation.BGR: (2, 1, 0),
    ChannelPermutation.RGB: (0, 1, 2),
}

_PERM_INVERSE: dict[ChannelPermutation, ChannelPermutation] = {
    ChannelPermutation.GBR: ChannelPermutation.BRG,
    ChannelPermutation.BRG: ChannelPermutation.GBR,
    ChannelPermutation.GRB: ChannelPermutation.GRB,
    ChannelPermutation.RBG: ChannelPermutation.RBG,
    ChannelPermutation.BGR: ChannelPermutation.BGR,
    ChannelPermutation.RGB: ChannelPermutation.RGB,
}

_PERM_INVERSE_IDX: dict[ChannelPermutation, tuple[int, int, int]] = {
    perm: _PERM_FORWARD_IDX[inv] for perm, inv in _PERM_INVERSE.items()
}


def inverse_channel_permutation(perm: ChannelPermutation | str) -> ChannelPermutation:
    """Return the exact inverse RGB channel permutation for ``perm``."""
    return _PERM_INVERSE[ChannelPermutation(perm)]


@dataclass(frozen=True)
class ObfuscateConfig:
    """Deterministic, serializable recipe for lossless Forward / Reverse obfuscation."""

    flip_vertical: bool = True
    flip_horizontal: bool = False
    color_mode: ColorSwitchMode = ColorSwitchMode.CHANNEL_PERMUTATION
    channel_perm: ChannelPermutation = ChannelPermutation.GBR
    seed: int = 20261231
    custom_xor_rgb: tuple[int, int, int] | None = None
    custom_bit_rot: tuple[int, int, int] | None = None
    algorithm_version: str = OBFUSCATE_ALGORITHM_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.color_mode, ColorSwitchMode):
            object.__setattr__(self, "color_mode", ColorSwitchMode(self.color_mode))
        if not isinstance(self.channel_perm, ChannelPermutation):
            object.__setattr__(self, "channel_perm", ChannelPermutation(self.channel_perm))
        object.__setattr__(self, "flip_vertical", bool(self.flip_vertical))
        object.__setattr__(self, "flip_horizontal", bool(self.flip_horizontal))
        seed_i = int(self.seed)
        if seed_i < 0:
            raise ComixError(
                ErrorCode.E_INVALID_GEOMETRY,
                f"Obfuscation seed must be non-negative, got {seed_i}.",
            )
        object.__setattr__(self, "seed", seed_i)
        if self.custom_xor_rgb is not None:
            if len(self.custom_xor_rgb) != 3 or any(
                not (0 <= int(v) <= 255) for v in self.custom_xor_rgb
            ):
                raise ComixError(
                    ErrorCode.E_INVALID_GEOMETRY,
                    "custom_xor_rgb must be 3 integers in 0..255.",
                )
            object.__setattr__(
                self,
                "custom_xor_rgb",
                (
                    int(self.custom_xor_rgb[0]),
                    int(self.custom_xor_rgb[1]),
                    int(self.custom_xor_rgb[2]),
                ),
            )
        if self.custom_bit_rot is not None:
            if len(self.custom_bit_rot) != 3 or any(
                not (0 <= int(v) <= 7) for v in self.custom_bit_rot
            ):
                raise ComixError(
                    ErrorCode.E_INVALID_GEOMETRY,
                    "custom_bit_rot must be 3 integers in 0..7.",
                )
            object.__setattr__(
                self,
                "custom_bit_rot",
                (
                    int(self.custom_bit_rot[0]),
                    int(self.custom_bit_rot[1]),
                    int(self.custom_bit_rot[2]),
                ),
            )

    def resolved_xor_and_rot(self) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        """Return deterministic ``(xor_rgb, bit_rot_rgb)`` used by ``SEEDED_XOR`` mode."""
        rng = SplitMix64(self.seed)
        # Ensure non-zero default XOR bytes so seeded scramble visibly changes values
        derived_xor = (rng.randint(1, 255), rng.randint(1, 255), rng.randint(1, 255))
        derived_rot = (rng.randint(0, 7), rng.randint(0, 7), rng.randint(0, 7))
        xor_rgb = self.custom_xor_rgb if self.custom_xor_rgb is not None else derived_xor
        rot_rgb = self.custom_bit_rot if self.custom_bit_rot is not None else derived_rot
        return xor_rgb, rot_rgb

    def resolved_color_shift(self) -> tuple[tuple[int, int, int], tuple[bool, bool, bool]]:
        """Return deterministic ``(offsets_rgb, invert_rgb)`` for ``SEEDED_COLOR_SHIFT``.

        Guarantees that pure black ``(0,0,0)``, pure white ``(255,255,255)``, and every
        neutral grey ``(g,g,g)`` map to vivid, mutually distinct chromatic colors while
        keeping shading smooth and 100% bijectively reversible.
        """
        rng = SplitMix64(self.seed ^ 0xA5A55A5A)
        inverts = (bool(rng.randint(0, 1)), bool(rng.randint(0, 1)), bool(rng.randint(0, 1)))
        # Ensure at least one channel is inverted and at least one is non-inverted, or
        # pick well-separated offsets on the 256-circle so R, G, B never collapse to grey.
        o0 = rng.randint(24, 231)
        o1 = (o0 + rng.randint(48, 120)) & 0xFF
        o2 = (o1 + rng.randint(48, 120)) & 0xFF
        # Shuffle channel assignment of the 3 separated offsets deterministically
        offs = [o0, o1, o2]
        for i in range(2, 0, -1):
            j = rng.randint(0, i)
            offs[i], offs[j] = offs[j], offs[i]
        return (offs[0], offs[1], offs[2]), inverts

    def is_noop(self) -> bool:
        """Return True when the recipe performs no spatial flip and no color transform."""
        if self.flip_vertical or self.flip_horizontal:
            return False
        if self.channel_perm != ChannelPermutation.RGB:
            return False
        if self.color_mode == ColorSwitchMode.CHANNEL_PERMUTATION:
            return True
        if self.color_mode == ColorSwitchMode.SEEDED_XOR:
            xor_rgb, rot_rgb = self.resolved_xor_and_rot()
            return xor_rgb == (0, 0, 0) and rot_rgb == (0, 0, 0)
        return False

    def describe(self, *, direction: str = "forward") -> str:
        """Concise human-readable description of the active forward or reverse transform."""
        flips: list[str] = []
        if self.flip_vertical:
            flips.append("Vertical Flip")
        if self.flip_horizontal:
            flips.append("Horizontal Flip")
        flip_s = " + ".join(flips) if flips else "No Flip"

        inv_perm = inverse_channel_permutation(self.channel_perm)
        if direction == "reverse":
            perm_s = f"RGB ← {self.channel_perm.value} (via {inv_perm.value})"
            if self.color_mode == ColorSwitchMode.SEEDED_COLOR_SHIFT:
                col_s = f"Inv Full Color Randomize (seed {self.seed}) + {perm_s}"
            elif self.color_mode == ColorSwitchMode.SEEDED_XOR:
                xor_rgb, rot_rgb = self.resolved_xor_and_rot()
                col_s = (
                    f"Inv XOR/Rot ({xor_rgb[0]:02X},{xor_rgb[1]:02X},{xor_rgb[2]:02X} / "
                    f"rot {rot_rgb[0]},{rot_rgb[1]},{rot_rgb[2]}) + {perm_s}"
                )
            elif self.color_mode == ColorSwitchMode.SEEDED_LUT:
                col_s = f"Inv 0–255 LUT (seed {self.seed}) + {perm_s}"
            else:
                col_s = perm_s
            return f"{col_s} · {flip_s}"

        perm_s = f"RGB → {self.channel_perm.value}"
        if self.color_mode == ColorSwitchMode.SEEDED_COLOR_SHIFT:
            col_s = f"{perm_s} + Full Color Randomize (seed {self.seed})"
        elif self.color_mode == ColorSwitchMode.SEEDED_XOR:
            xor_rgb, rot_rgb = self.resolved_xor_and_rot()
            col_s = (
                f"{perm_s} + XOR/Rot ({xor_rgb[0]:02X},{xor_rgb[1]:02X},{xor_rgb[2]:02X} / "
                f"rot {rot_rgb[0]},{rot_rgb[1]},{rot_rgb[2]})"
            )
        elif self.color_mode == ColorSwitchMode.SEEDED_LUT:
            col_s = f"{perm_s} + 0–255 LUT (seed {self.seed})"
        else:
            col_s = perm_s
        return f"{flip_s} · {col_s}"

    def to_recipe_code(self) -> str:
        """Encode config into a compact, copyable ASCII recipe string."""
        vf = "V1" if self.flip_vertical else "V0"
        hf = "H1" if self.flip_horizontal else "H0"
        if self.color_mode == ColorSwitchMode.CHANNEL_PERMUTATION:
            return f"{RECIPE_PREFIX}:{vf}:{hf}:PERM:{self.channel_perm.value}"
        if self.color_mode == ColorSwitchMode.SEEDED_COLOR_SHIFT:
            return f"{RECIPE_PREFIX}:{vf}:{hf}:SHIFT:{self.channel_perm.value}:S{self.seed}"
        if self.color_mode == ColorSwitchMode.SEEDED_LUT:
            return f"{RECIPE_PREFIX}:{vf}:{hf}:LUT:{self.channel_perm.value}:S{self.seed}"
        # SEEDED_XOR
        if self.custom_xor_rgb is not None or self.custom_bit_rot is not None:
            xor_rgb, rot_rgb = self.resolved_xor_and_rot()
            k_str = f"K{xor_rgb[0]:02X}-{xor_rgb[1]:02X}-{xor_rgb[2]:02X}"
            r_str = f"R{rot_rgb[0]}-{rot_rgb[1]}-{rot_rgb[2]}"
            return (
                f"{RECIPE_PREFIX}:{vf}:{hf}:XOR:{self.channel_perm.value}:"
                f"S{self.seed}:{k_str}:{r_str}"
            )
        return f"{RECIPE_PREFIX}:{vf}:{hf}:XOR:{self.channel_perm.value}:S{self.seed}"

    @classmethod
    def from_recipe_code(cls, code: str) -> ObfuscateConfig:
        """Parse a recipe string created by :meth:`to_recipe_code`."""
        raw = code.strip()
        parts = raw.split(":")
        if len(parts) < 5 or parts[0] != RECIPE_PREFIX:
            raise ComixError(
                ErrorCode.E_INVALID_GEOMETRY,
                f"Invalid obfuscation recipe code '{raw}'. Expected prefix '{RECIPE_PREFIX}:...'.",
            )
        vf_s, hf_s, mode_tok, perm_tok = parts[1], parts[2], parts[3].upper(), parts[4].upper()
        if vf_s not in {"V0", "V1"} or hf_s not in {"H0", "H1"}:
            raise ComixError(
                ErrorCode.E_INVALID_GEOMETRY,
                f"Invalid flip flags in recipe code '{raw}'.",
            )
        try:
            perm = ChannelPermutation(perm_tok)
        except ValueError as exc:
            raise ComixError(
                ErrorCode.E_INVALID_GEOMETRY,
                f"Unknown channel permutation '{perm_tok}' in recipe code.",
            ) from exc

        flip_v = vf_s == "V1"
        flip_h = hf_s == "H1"
        if mode_tok == "PERM":
            return cls(
                flip_vertical=flip_v,
                flip_horizontal=flip_h,
                color_mode=ColorSwitchMode.CHANNEL_PERMUTATION,
                channel_perm=perm,
            )

        if mode_tok in {"LUT", "SHIFT"}:
            if len(parts) < 6 or not parts[5].startswith("S"):
                raise ComixError(
                    ErrorCode.E_INVALID_GEOMETRY,
                    f"Missing seed in {mode_tok} recipe code '{raw}'.",
                )
            try:
                seed = int(parts[5][1:])
            except ValueError as exc:
                raise ComixError(
                    ErrorCode.E_INVALID_GEOMETRY,
                    f"Invalid seed '{parts[5]}' in recipe code.",
                ) from exc
            cmode = (
                ColorSwitchMode.SEEDED_COLOR_SHIFT
                if mode_tok == "SHIFT"
                else ColorSwitchMode.SEEDED_LUT
            )
            return cls(
                flip_vertical=flip_v,
                flip_horizontal=flip_h,
                color_mode=cmode,
                channel_perm=perm,
                seed=seed,
            )

        if mode_tok == "XOR":
            if len(parts) < 6 or not parts[5].startswith("S"):
                raise ComixError(
                    ErrorCode.E_INVALID_GEOMETRY,
                    f"Missing seed in XOR recipe code '{raw}'.",
                )
            try:
                seed = int(parts[5][1:])
            except ValueError as exc:
                raise ComixError(
                    ErrorCode.E_INVALID_GEOMETRY,
                    f"Invalid seed '{parts[5]}' in recipe code.",
                ) from exc
            custom_xor: tuple[int, int, int] | None = None
            custom_rot: tuple[int, int, int] | None = None
            for extra in parts[6:]:
                if extra.startswith("K"):
                    try:
                        hx = extra[1:].split("-")
                        if len(hx) != 3:
                            raise ValueError("need 3 hex bytes")
                        custom_xor = (int(hx[0], 16), int(hx[1], 16), int(hx[2], 16))
                    except ValueError as exc:
                        raise ComixError(
                            ErrorCode.E_INVALID_GEOMETRY,
                            f"Invalid custom XOR key '{extra}' in recipe code.",
                        ) from exc
                elif extra.startswith("R"):
                    try:
                        rs = extra[1:].split("-")
                        if len(rs) != 3:
                            raise ValueError("need 3 bit rotations")
                        custom_rot = (int(rs[0]), int(rs[1]), int(rs[2]))
                    except ValueError as exc:
                        raise ComixError(
                            ErrorCode.E_INVALID_GEOMETRY,
                            f"Invalid custom bit-rotation '{extra}' in recipe code.",
                        ) from exc
            return cls(
                flip_vertical=flip_v,
                flip_horizontal=flip_h,
                color_mode=ColorSwitchMode.SEEDED_XOR,
                channel_perm=perm,
                seed=seed,
                custom_xor_rgb=custom_xor,
                custom_bit_rot=custom_rot,
            )

        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Unknown color mode token '{mode_tok}' in recipe code '{raw}'.",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "comix_obfuscate_v1",
            "schema_version": OBFUSCATE_SCHEMA_VERSION,
            "algorithm_version": self.algorithm_version,
            "flip_vertical": self.flip_vertical,
            "flip_horizontal": self.flip_horizontal,
            "color_mode": self.color_mode.value,
            "channel_perm": self.channel_perm.value,
            "seed": self.seed,
            "custom_xor_rgb": list(self.custom_xor_rgb) if self.custom_xor_rgb else None,
            "custom_bit_rot": list(self.custom_bit_rot) if self.custom_bit_rot else None,
            "recipe_code": self.to_recipe_code(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ObfuscateConfig:
        if not isinstance(data, dict):
            raise ComixError(
                ErrorCode.E_CORRUPT_FILE,
                "Obfuscation preset JSON must be an object.",
            )
        ver = int(data.get("schema_version", OBFUSCATE_SCHEMA_VERSION))
        if ver > OBFUSCATE_SCHEMA_VERSION:
            raise ComixError(
                ErrorCode.E_SCHEMA_VERSION,
                f"Unsupported obfuscation preset schema_version {ver}.",
            )
        raw_xor = data.get("custom_xor_rgb")
        raw_rot = data.get("custom_bit_rot")
        return cls(
            flip_vertical=bool(data.get("flip_vertical", True)),
            flip_horizontal=bool(data.get("flip_horizontal", False)),
            color_mode=ColorSwitchMode(str(data.get("color_mode", "channel_permutation"))),
            channel_perm=ChannelPermutation(str(data.get("channel_perm", "GBR"))),
            seed=int(data.get("seed", 20261231)),
            custom_xor_rgb=(
                (int(raw_xor[0]), int(raw_xor[1]), int(raw_xor[2]))
                if isinstance(raw_xor, (list, tuple)) and len(raw_xor) == 3
                else None
            ),
            custom_bit_rot=(
                (int(raw_rot[0]), int(raw_rot[1]), int(raw_rot[2]))
                if isinstance(raw_rot, (list, tuple)) and len(raw_rot) == 3
                else None
            ),
            algorithm_version=str(data.get("algorithm_version", OBFUSCATE_ALGORITHM_VERSION)),
        )


def save_obfuscate_preset(config: ObfuscateConfig, path: Path | str) -> Path:
    """Write ``config`` to a UTF-8 JSON preset file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(config.to_dict(), indent=2) + "\n", encoding="utf-8")
    return target


def load_obfuscate_preset(path: Path | str) -> ObfuscateConfig:
    """Load an :class:`ObfuscateConfig` from a JSON preset file."""
    src = Path(path)
    try:
        raw = json.loads(src.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ComixError(
            ErrorCode.E_CORRUPT_FILE,
            f"Could not read obfuscation preset '{src.name}': {exc}",
        ) from exc
    return ObfuscateConfig.from_dict(raw)


def _validate_image_array(img: np.ndarray) -> int:
    """Validate that ``img`` is an (H, W, 3) or (H, W, 4) uint8 array; return channel count."""
    if not isinstance(img, np.ndarray) or img.dtype != np.uint8:
        raise ComixError(
            ErrorCode.E_CORRUPT_FILE,
            "Obfuscate transform requires a uint8 NumPy array.",
        )
    if img.ndim != 3 or img.shape[2] not in (3, 4) or img.shape[0] < 1 or img.shape[1] < 1:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Expected non-empty RGB (H,W,3) or RGBA (H,W,4) uint8 array, got shape={img.shape}.",
        )
    return int(img.shape[2])


def _build_seeded_luts(seed: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Build 3 deterministic per-channel bijective 0..255 LUTs and their exact inverses."""
    rng = SplitMix64(seed)
    fwd_luts: list[np.ndarray] = []
    inv_luts: list[np.ndarray] = []
    for _ch in range(3):
        table = list(range(256))
        # Fisher-Yates shuffle using deterministic SplitMix64
        for i in range(255, 0, -1):
            j = rng.randint(0, i)
            table[i], table[j] = table[j], table[i]
        fwd = np.asarray(table, dtype=np.uint8)
        inv = np.empty(256, dtype=np.uint8)
        inv[fwd] = np.arange(256, dtype=np.uint8)
        fwd_luts.append(fwd)
        inv_luts.append(inv)
    return fwd_luts, inv_luts


def _build_xor_rot_luts(
    xor_rgb: tuple[int, int, int],
    rot_rgb: tuple[int, int, int],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Precompute exact 256-entry LUTs for ``rotl8(v ^ k, r)`` and its exact inverse."""
    vals = np.arange(256, dtype=np.uint16)
    fwd_luts: list[np.ndarray] = []
    inv_luts: list[np.ndarray] = []
    for ch in range(3):
        k = int(xor_rgb[ch]) & 0xFF
        r = int(rot_rgb[ch]) & 7
        xored = vals ^ k
        if r == 0:
            fwd_u16 = xored
        else:
            fwd_u16 = ((xored << r) | (xored >> (8 - r))) & 0xFF
        fwd = fwd_u16.astype(np.uint8)
        inv = np.empty(256, dtype=np.uint8)
        inv[fwd] = np.arange(256, dtype=np.uint8)
        fwd_luts.append(fwd)
        inv_luts.append(inv)
    return fwd_luts, inv_luts


def _build_color_shift_luts(
    offsets_rgb: tuple[int, int, int],
    inverts_rgb: tuple[bool, bool, bool],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Build exact 256-entry LUTs for per-channel invert + modular offset and their inverses."""
    vals = np.arange(256, dtype=np.uint16)
    fwd_luts: list[np.ndarray] = []
    inv_luts: list[np.ndarray] = []
    for ch in range(3):
        v = (255 - vals) if inverts_rgb[ch] else vals
        fwd = ((v + int(offsets_rgb[ch])) & 0xFF).astype(np.uint8)
        inv = np.empty(256, dtype=np.uint8)
        inv[fwd] = np.arange(256, dtype=np.uint8)
        fwd_luts.append(fwd)
        inv_luts.append(inv)
    return fwd_luts, inv_luts


def forward_obfuscate(img: np.ndarray, config: ObfuscateConfig) -> np.ndarray:
    """Apply lossless forward flip + RGB color transform (alpha channel untouched)."""
    channels = _validate_image_array(img)
    out = np.ascontiguousarray(img, dtype=np.uint8)

    # 1. Spatial flips (moves RGB and alpha pixels together with zero interpolation)
    if config.flip_vertical:
        out = out[::-1, :, :]
    if config.flip_horizontal:
        out = out[:, ::-1, :]

    out = np.ascontiguousarray(out.copy(), dtype=np.uint8)

    # 2. RGB channel permutation (alpha at index 3 is strictly untouched)
    perm_idx = _PERM_FORWARD_IDX[config.channel_perm]
    if perm_idx != (0, 1, 2):
        rgb = out[..., :3]
        out[..., :3] = rgb[..., perm_idx]

    # 3. Optional per-channel bijective 0..255 value transform on RGB only
    if config.color_mode == ColorSwitchMode.SEEDED_COLOR_SHIFT:
        offs, invs = config.resolved_color_shift()
        fwd_luts, _ = _build_color_shift_luts(offs, invs)
        for ch in range(3):
            out[..., ch] = fwd_luts[ch][out[..., ch]]
    elif config.color_mode == ColorSwitchMode.SEEDED_XOR:
        xor_rgb, rot_rgb = config.resolved_xor_and_rot()
        fwd_luts, _ = _build_xor_rot_luts(xor_rgb, rot_rgb)
        for ch in range(3):
            out[..., ch] = fwd_luts[ch][out[..., ch]]
    elif config.color_mode == ColorSwitchMode.SEEDED_LUT:
        fwd_luts, _ = _build_seeded_luts(config.seed)
        for ch in range(3):
            out[..., ch] = fwd_luts[ch][out[..., ch]]

    assert out.shape == img.shape and out.shape[2] == channels
    return out


def reverse_obfuscate(img: np.ndarray, config: ObfuscateConfig) -> np.ndarray:
    """Exact inverse of :func:`forward_obfuscate` for any input RGB or RGBA uint8 image."""
    channels = _validate_image_array(img)
    out = np.ascontiguousarray(img.copy(), dtype=np.uint8)

    # 1. Exact inverse of per-channel bijective 0..255 value transform (RGB only)
    if config.color_mode == ColorSwitchMode.SEEDED_COLOR_SHIFT:
        offs, invs = config.resolved_color_shift()
        _, inv_luts = _build_color_shift_luts(offs, invs)
        for ch in range(3):
            out[..., ch] = inv_luts[ch][out[..., ch]]
    elif config.color_mode == ColorSwitchMode.SEEDED_XOR:
        xor_rgb, rot_rgb = config.resolved_xor_and_rot()
        _, inv_luts = _build_xor_rot_luts(xor_rgb, rot_rgb)
        for ch in range(3):
            out[..., ch] = inv_luts[ch][out[..., ch]]
    elif config.color_mode == ColorSwitchMode.SEEDED_LUT:
        _, inv_luts = _build_seeded_luts(config.seed)
        for ch in range(3):
            out[..., ch] = inv_luts[ch][out[..., ch]]

    # 2. Exact inverse RGB channel permutation (alpha untouched)
    inv_idx = _PERM_INVERSE_IDX[config.channel_perm]
    if inv_idx != (0, 1, 2):
        rgb = out[..., :3]
        out[..., :3] = rgb[..., inv_idx]

    # 3. Exact inverse spatial flips (re-apply same flips)
    if config.flip_horizontal:
        out = out[:, ::-1, :]
    if config.flip_vertical:
        out = out[::-1, :, :]

    out = np.ascontiguousarray(out, dtype=np.uint8)
    assert out.shape == img.shape and out.shape[2] == channels
    return out
