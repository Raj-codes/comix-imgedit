"""Deterministic synthetic test fixture generator for Comix ImgEdit.

Generates repeatable fixtures into a caller-specified ``out_dir`` (e.g. ``tmp_path`` or
``build/fixtures``) so tests and screenshot scripts never pollute the repository root.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import png
from PIL import Image, ImageDraw

ALPHA_CYCLE = np.array([0, 1, 127, 254, 255], dtype=np.uint8)


def unique_rgba(w: int, h: int) -> np.ndarray:
    """Build an RGBA8 array (H, W, 4) where every (x, y) up to 4K+ encodes uniquely.

    Guarantees:
    - Every pixel (x, y) has a unique (R, G, B) triple for w, h <= 4096.
    - Alpha cycles through {0, 1, 127, 254, 255}.
    - RGB is guaranteed nonzero under A == 0 so strict vs transparent-normalized
      equality checks exercise nonzero transparent RGB bytes.
    """
    if w <= 0 or h <= 0:
        raise ValueError(f"Dimensions must be positive, got {w}x{h}")

    xs = np.arange(w, dtype=np.int64)[None, :]  # (1, W)
    ys = np.arange(h, dtype=np.int64)[:, None]  # (H, 1)

    r = (xs & 0xFF).astype(np.uint8)
    g = (ys & 0xFF).astype(np.uint8)
    # High-byte encoding: (x >> 8) in [0..15] and (y >> 8) in [0..15] combine into
    # an injective 8-bit index ((x >> 8) | ((y >> 8) << 4)), XORed with a function of
    # the already-fixed low bytes (r, g) so (R, G, B) uniquely determines (x, y).
    hi_pack = ((xs >> 8) & 0x0F) | (((ys >> 8) & 0x0F) << 4)
    low_mix = ((xs & 0xFF) * 37 + (ys & 0xFF) * 73 + ((xs ^ ys) & 0xFF)) & 0xFF
    b = ((hi_pack ^ low_mix) & 0xFF).astype(np.uint8)

    r_full = np.broadcast_to(r, (h, w)).copy()
    g_full = np.broadcast_to(g, (h, w)).copy()
    b_full = b.copy()

    # Alpha cycles through {0, 1, 127, 254, 255}
    idx = (xs + ys * 3) % len(ALPHA_CYCLE)
    a_full = ALPHA_CYCLE[idx]

    # Guarantee nonzero RGB wherever A == 0 while preserving full uniqueness:
    # Only pixel (x=0, y=0) has r==0, g==0, hi_pack==0, low_mix==0 -> b==0.
    # Make sure (0, 0) never gets A == 0, or if any (r|g|b)==0 coincides with A==0,
    # shift the alpha cycle phase by +1 for that pixel? Even simpler: shift the global
    # cycle phase by +1 so (0, 0) has A = 1, and verify any other (r==0, g==0, b==0)
    # cannot exist for x, y < 4096!
    idx_shifted = (xs + ys * 3 + 1) % len(ALPHA_CYCLE)
    a_full = ALPHA_CYCLE[idx_shifted].copy()

    # Defensive check for w, h > 4096 where hi_pack wraps: ensure nonzero RGB when A == 0
    zero_rgb_and_a0 = (a_full == 0) & (r_full == 0) & (g_full == 0) & (b_full == 0)
    if np.any(zero_rgb_and_a0):
        b_full[zero_rgb_and_a0] = 0xA5

    return np.ascontiguousarray(np.stack([r_full, g_full, b_full, a_full], axis=-1), dtype=np.uint8)


def make_square_512() -> np.ndarray:
    """512x512 unique RGBA8 with structured transparent and semi-transparent regions."""
    arr = unique_rgba(512, 512)
    # Quadrant bands with explicit alpha regimes while preserving unique nonzero RGB
    # Top-left region [32:160, 32:160]: fully transparent A=0 with guaranteed nonzero RGB
    sub = arr[32:160, 32:160]
    sub[..., 3] = 0
    zero_rgb = (sub[..., 0] == 0) & (sub[..., 1] == 0) & (sub[..., 2] == 0)
    sub[..., 2][zero_rgb] = 137

    # Top-right region [32:160, 352:480]: semi-transparent A=127
    arr[32:160, 352:480, 3] = 127
    # Bottom-left region [352:480, 32:160]: near-transparent A=1
    arr[352:480, 32:160, 3] = 1
    # Bottom-right region [352:480, 352:480]: near-opaque A=254
    arr[352:480, 352:480, 3] = 254
    # Center region [192:320, 192:320]: fully opaque A=255
    arr[192:320, 192:320, 3] = 255
    return np.ascontiguousarray(arr, dtype=np.uint8)


def write_rgba8_png_pypng(arr: np.ndarray, path: Path) -> None:
    """Write lossless RGBA8 PNG via pypng without modifying RGB under alpha == 0."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr_c = np.ascontiguousarray(arr, dtype=np.uint8)
    h, w, c = arr_c.shape
    if c != 4:
        raise ValueError(f"Expected 4 channels, got {c}")
    rows = arr_c.reshape(h, w * 4)
    writer = png.Writer(width=w, height=h, greyscale=False, alpha=True, bitdepth=8)
    with path.open("wb") as f:
        writer.write(f, rows.tolist())


def write_rgba16_png_pypng(arr16: np.ndarray, path: Path) -> None:
    """Write lossless 16-bit RGBA PNG via pypng."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr_c = np.ascontiguousarray(arr16, dtype=np.uint16)
    h, w, c = arr_c.shape
    if c != 4:
        raise ValueError(f"Expected 4 channels, got {c}")
    rows = arr_c.reshape(h, w * 4)
    writer = png.Writer(width=w, height=h, greyscale=False, alpha=True, bitdepth=16)
    with path.open("wb") as f:
        writer.write(f, rows.tolist())


def write_exif6_jpeg(path: Path, width: int = 64, height: int = 48) -> None:
    """Write an oriented JPEG carrying EXIF Orientation tag 274 = 6 (Rotate 90 CW).

    Stored raw JPEG dimensions are (width=64, height=48) with distinct corner colors;
    once transposed upright by EXIF orientation 6, canonical size becomes (48, 64)
    (width=48, height=64).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    # Distinct quadrants so orientation transpose is verifiable
    arr[: height // 2, : width // 2] = (230, 40, 40)  # raw top-left: red
    arr[: height // 2, width // 2 :] = (40, 210, 60)  # raw top-right: green
    arr[height // 2 :, : width // 2] = (40, 80, 235)  # raw bottom-left: blue
    arr[height // 2 :, width // 2 :] = (240, 215, 45)  # raw bottom-right: yellow

    img = Image.fromarray(arr, mode="RGB")
    exif = Image.Exif()
    exif[274] = 6  # Orientation = 6 (90 CW)
    img.save(path, format="JPEG", quality=98, subsampling=0, exif=exif.tobytes())


def write_exact_16bit_png(path: Path, width: int = 32, height: int = 32) -> np.ndarray:
    """Write RGBA16 PNG where every sample satisfies ``v % 257 == 0``.

    Returns the exact expected RGBA8 uint8 array ``(arr16 // 257).astype(np.uint8)``.
    """
    base8 = unique_rgba(width, height)
    arr16 = base8.astype(np.uint16) * np.uint16(257)
    write_rgba16_png_pypng(arr16, path)
    return base8


def write_nonexact_16bit_png(path: Path, width: int = 32, height: int = 32) -> np.ndarray:
    """Write RGBA16 PNG with values NOT divisible by 257 (triggers E_BIT_DEPTH)."""
    base8 = unique_rgba(width, height)
    arr16 = base8.astype(np.uint16) * np.uint16(257)
    # Perturb interior samples so v % 257 != 0
    arr16[..., 0] = np.bitwise_xor(arr16[..., 0], np.uint16(0x0003))
    arr16[0, 0, 1] = np.uint16(1000)  # 1000 % 257 == 229 != 0
    write_rgba16_png_pypng(arr16, path)
    return arr16


def write_rgb_no_alpha_png(path: Path, width: int = 32, height: int = 32) -> np.ndarray:
    """Write RGB8 PNG without an alpha channel. Returns RGB8 array (H, W, 3)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rgba = unique_rgba(width, height)
    rgb = np.ascontiguousarray(rgba[..., :3], dtype=np.uint8)
    Image.fromarray(rgb, mode="RGB").save(path, format="PNG", compress_level=6)
    return rgb


def write_corrupt_truncated_png(path: Path) -> None:
    """Write a truncated PNG byte stream that must fail decoding with E_CORRUPT_FILE."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_full = path.with_suffix(".full_tmp.png")
    write_rgba8_png_pypng(unique_rgba(24, 24), tmp_full)
    raw = tmp_full.read_bytes()
    tmp_full.unlink(missing_ok=True)
    # Keep magic + IHDR + partial IDAT, dropping tail & IEND
    truncated_len = max(36, len(raw) // 2)
    path.write_bytes(raw[:truncated_len])


def make_demo_comic_1280x720() -> np.ndarray:
    """Create a crisp 1280x720 synthetic comic/editorial geometric illustration.

    Purely synthetic procedural artwork (zero copyrighted content):
    - Multi-panel editorial comic layout with crisp ink borders and gutters
    - Smooth dusk-to-gold background gradient & halftone dot accents
    - Colorful geometric shapes & speech/caption blocks (no external fonts required)
    - Stylized geometric portrait silhouette with a distinct cheek highlight
      (ideal target region for demonstrating patch selection & Replace review diff)
    """
    w, h = 1280, 720
    # Base paper canvas
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]

    bg = np.empty((h, w, 4), dtype=np.uint8)
    bg[..., 0] = np.clip(244 - 18 * ys, 0, 255).astype(np.uint8)
    bg[..., 1] = np.clip(241 - 22 * ys, 0, 255).astype(np.uint8)
    bg[..., 2] = np.clip(234 - 14 * xs, 0, 255).astype(np.uint8)
    bg[..., 3] = 255

    img = Image.fromarray(bg, mode="RGBA")
    draw = ImageDraw.Draw(img, "RGBA")

    ink = (24, 26, 34, 255)

    # Panel 1 (left wide editorial hero panel): [36, 36, 780, 684]
    p1 = (36, 36, 780, 684)
    # Gradient sky fill inside Panel 1
    p1_w = p1[2] - p1[0]
    p1_h = p1[3] - p1[1]
    py = np.linspace(0.0, 1.0, p1_h, dtype=np.float32)[:, None]
    px = np.linspace(0.0, 1.0, p1_w, dtype=np.float32)[None, :]
    sky = np.empty((p1_h, p1_w, 4), dtype=np.uint8)
    sky[..., 0] = np.clip(38 + 185 * (py**1.15) + 22 * px, 0, 255).astype(np.uint8)
    sky[..., 1] = np.clip(58 + 118 * py + 15 * (1.0 - px), 0, 255).astype(np.uint8)
    sky[..., 2] = np.clip(118 + 64 * (1.0 - py), 0, 255).astype(np.uint8)
    sky[..., 3] = 255

    # Subtle diagonal halftone dots in upper-left of Panel 1
    gy, gx = np.ogrid[:p1_h, :p1_w]
    dot_cell_x = (gx % 16) - 8
    dot_cell_y = (gy % 16) - 8
    dot_mask = (dot_cell_x * dot_cell_x + dot_cell_y * dot_cell_y <= 10) & (gy < 260)
    sky[dot_mask, 0] = np.clip(sky[dot_mask, 0].astype(np.int32) + 24, 0, 255).astype(np.uint8)
    sky[dot_mask, 1] = np.clip(sky[dot_mask, 1].astype(np.int32) + 20, 0, 255).astype(np.uint8)
    sky[dot_mask, 2] = np.clip(sky[dot_mask, 2].astype(np.int32) + 28, 0, 255).astype(np.uint8)

    img.paste(Image.fromarray(sky, mode="RGBA"), (p1[0], p1[1]))

    # Sun disc & geometric rays in Panel 1
    draw.ellipse((460, 88, 690, 318), fill=(252, 206, 84, 255), outline=ink, width=4)
    draw.ellipse((492, 120, 658, 286), fill=(255, 229, 132, 255))

    # Diagonal architectural backdrop shards
    draw.polygon(
        [(36, 520), (250, 340), (410, 684), (36, 684)],
        fill=(48, 76, 126, 255),
        outline=ink,
    )
    draw.polygon(
        [(520, 684), (665, 390), (780, 465), (780, 684)],
        fill=(62, 96, 146, 255),
        outline=ink,
    )

    # Stylized geometric portrait silhouette in Panel 1 (centered around x=390, y=380)
    # Shoulders / collar cloak
    draw.polygon(
        [(180, 684), (255, 495), (535, 495), (615, 684)],
        fill=(32, 39, 58, 255),
        outline=ink,
    )
    draw.polygon(
        [(335, 495), (395, 585), (455, 495)],
        fill=(232, 92, 74, 255),
        outline=ink,
    )
    # Neck
    draw.rectangle((362, 418, 428, 508), fill=(234, 182, 152, 255), outline=ink, width=4)
    # Geometric hair back layer
    draw.polygon(
        [(268, 250), (320, 158), (475, 158), (526, 260), (505, 445), (282, 445)],
        fill=(29, 35, 52, 255),
        outline=ink,
    )
    # Stylized face silhouette
    draw.pieslice(
        (304, 212, 486, 438),
        start=0,
        end=360,
        fill=(244, 198, 168, 255),
        outline=ink,
        width=4,
    )
    # Planar cel-shaded shadow side of face
    draw.polygon(
        [(395, 216), (472, 265), (468, 378), (395, 434), (395, 340)],
        fill=(224, 168, 138, 180),
    )
    # Crisp geometric bangs
    draw.polygon(
        [
            (296, 275),
            (325, 186),
            (470, 186),
            (494, 278),
            (452, 244),
            (416, 282),
            (384, 242),
            (342, 284),
        ],
        fill=(38, 48, 74, 255),
        outline=ink,
    )
    # Stylized eyes (clean geometric bars/arcs)
    draw.rounded_rectangle((334, 304, 374, 322), radius=6, fill=ink)
    draw.rounded_rectangle((416, 304, 456, 322), radius=6, fill=ink)
    draw.ellipse((356, 308, 366, 318), fill=(255, 255, 255, 255))
    draw.ellipse((438, 308, 448, 318), fill=(255, 255, 255, 255))
    # Nose & mouth minimalist ink lines
    draw.line([(395, 322), (387, 356), (401, 360)], fill=ink, width=4)
    draw.line([(374, 388), (416, 384)], fill=ink, width=4)

    # Distinct cheek highlight (target region around (424..468, 336..368)!)
    draw.ellipse((422, 336, 468, 366), fill=(255, 132, 128, 235), outline=ink, width=2)
    draw.ellipse((434, 342, 452, 352), fill=(255, 238, 232, 255))

    # Clean graphic speech balloon (pure geometric lines representing dialogue)
    draw.rounded_rectangle(
        (74, 74, 304, 176),
        radius=18,
        fill=(255, 253, 248, 255),
        outline=ink,
        width=4,
    )
    draw.polygon([(224, 174), (262, 174), (288, 218)], fill=(255, 253, 248, 255), outline=ink)
    draw.line([(226, 174), (260, 174)], fill=(255, 253, 248, 255), width=5)
    draw.rounded_rectangle((102, 102, 266, 114), radius=4, fill=(44, 52, 72, 255))
    draw.rounded_rectangle((102, 126, 236, 138), radius=4, fill=(92, 104, 132, 255))
    draw.rounded_rectangle((102, 148, 190, 158), radius=4, fill=(232, 92, 74, 255))

    # Panel 1 crisp outer frame
    draw.rectangle(p1, outline=ink, width=5)

    # Panel 2 (top-right geometric action/emblem panel): [808, 36, 1244, 344]
    p2 = (808, 36, 1244, 344)
    draw.rectangle(p2, fill=(42, 142, 138, 255), outline=ink, width=5)
    # Concentric burst lines & polygon star emblem
    cx, cy = 1026, 190
    rings = [
        (118, (64, 176, 168, 255)),
        (86, (246, 196, 78, 255)),
        (52, (234, 88, 72, 255)),
    ]
    for r_step, col in rings:
        draw.ellipse(
            (cx - r_step, cy - r_step, cx + r_step, cy + r_step),
            fill=col,
            outline=ink,
            width=4,
        )
    diamond = [(cx, cy - 66), (cx + 66, cy), (cx, cy + 66), (cx - 66, cy)]
    draw.polygon(diamond, fill=(255, 249, 236, 255), outline=ink)
    draw.rectangle(p2, outline=ink, width=5)

    # Panel 3 (bottom-right editorial city/color-block study): [808, 372, 1244, 684]
    p3 = (808, 372, 1244, 684)
    draw.rectangle(p3, fill=(44, 40, 68, 255), outline=ink, width=5)
    # Geometric skyline blocks with lit windows
    buildings = [
        ((832, 492, 916, 680), (76, 72, 116, 255)),
        ((904, 438, 1004, 680), (102, 94, 148, 255)),
        ((992, 468, 1104, 680), (62, 118, 152, 255)),
        ((1092, 418, 1218, 680), (86, 82, 128, 255)),
    ]
    for rect_b, col_b in buildings:
        draw.rectangle(rect_b, fill=col_b, outline=ink, width=4)
        bx0, by0, bx1, by1 = rect_b
        for wy in range(by0 + 18, by1 - 24, 30):
            for wx in range(bx0 + 16, bx1 - 22, 26):
                lit = ((wx + wy) // 13) % 3 != 0
                wcol = (255, 216, 102, 255) if lit else (36, 38, 58, 255)
                draw.rectangle((wx, wy, wx + 14, wy + 16), fill=wcol, outline=ink, width=1)
    # Crescent moon in Panel 3
    draw.ellipse((848, 396, 900, 448), fill=(255, 232, 142, 255), outline=ink, width=3)
    draw.ellipse((864, 392, 910, 438), fill=(44, 40, 68, 255))
    draw.rectangle(p3, outline=ink, width=5)

    return np.ascontiguousarray(np.asarray(img, dtype=np.uint8))


def generate_all_fixtures(out_dir: Path) -> dict[str, Path]:
    """Generate the complete Phase 1 synthetic fixture suite into ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {
        "ref_1920x1080": out_dir / "ref_1920x1080.png",
        "square_512": out_dir / "square_512.png",
        "exif6_jpeg": out_dir / "exif6_jpeg.jpg",
        "exact_16bit": out_dir / "exact_16bit.png",
        "nonexact_16bit": out_dir / "nonexact_16bit.png",
        "rgb_no_alpha": out_dir / "rgb_no_alpha.png",
        "corrupt_truncated": out_dir / "corrupt_truncated.png",
        "demo_comic_1280x720": out_dir / "demo_comic_1280x720.png",
    }

    write_rgba8_png_pypng(unique_rgba(1920, 1080), paths["ref_1920x1080"])
    write_rgba8_png_pypng(make_square_512(), paths["square_512"])
    write_exif6_jpeg(paths["exif6_jpeg"])
    write_exact_16bit_png(paths["exact_16bit"])
    write_nonexact_16bit_png(paths["nonexact_16bit"])
    write_rgb_no_alpha_png(paths["rgb_no_alpha"])
    write_corrupt_truncated_png(paths["corrupt_truncated"])
    write_rgba8_png_pypng(make_demo_comic_1280x720(), paths["demo_comic_1280x720"])

    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate deterministic synthetic test fixtures into --out-dir."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("build") / "fixtures",
        help="Destination directory for generated fixtures (default: build/fixtures).",
    )
    args = parser.parse_args(argv)
    created = generate_all_fixtures(args.out_dir)
    for name, p in created.items():
        print(f"{name}: {p} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
