"""Generate the unique Comix Fix application icon (multi-size .ico + 256px .png).

Design: dark comic-studio slate rounded tile with a crisp 3-panel comic page layout,
an elevated electric-blue/cyan precision patch popping out of a panel with pixel
registration crosshairs, and a subtle warm coral accent. Supersampled 4x (1024 -> 256)
for razor-sharp edges at every Windows icon size (16..256 px).
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "assets"


def render_comix_icon(size: int = 1024) -> Image.Image:
    """Render high-resolution RGBA icon at ``size x size``."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    s = size / 1024.0

    def p(v: float) -> int:
        return int(round(v * s))

    # 1. Rounded dark slate tile with subtle border
    pad = p(44)
    radius = p(210)
    draw.rounded_rectangle(
        [pad, pad, size - pad, size - pad],
        radius=radius,
        fill=(24, 27, 34, 255),
        outline=(59, 130, 246, 220),
        width=max(2, p(16)),
    )

    # Inner subtle top highlight
    draw.rounded_rectangle(
        [p(72), p(72), size - p(72), size - p(72)],
        radius=p(184),
        fill=(30, 34, 43, 255),
        outline=(52, 58, 72, 255),
        width=max(1, p(8)),
    )

    # 2. Comic page frame inside the tile (warm cream paper border)
    pg_x0, pg_y0, pg_x1, pg_y1 = p(170), p(165), p(854), p(859)
    draw.rounded_rectangle(
        [pg_x0, pg_y0, pg_x1, pg_y1],
        radius=p(42),
        fill=(244, 241, 232, 255),
    )

    # 3. Left tall comic panel (deep indigo-to-coral stylized look)
    draw.rectangle([p(206), p(204), p(516), p(820)], fill=(38, 48, 72, 255))
    # Stylized warm orange-coral silhouette accent in left panel
    draw.polygon(
        [(p(206), p(820)), (p(295), p(560)), (p(425), p(540)), (p(516), p(820))],
        fill=(232, 108, 66, 255),
    )
    draw.ellipse([p(268), p(266), p(454), p(452)], fill=(250, 204, 112, 255))
    draw.rectangle(
        [p(206), p(204), p(516), p(820)],
        outline=(18, 20, 26, 255),
        width=max(2, p(14)),
    )

    # 4. Top-right panel (teal) + bottom-right panel (slate)
    draw.rectangle(
        [p(548), p(204), p(818), p(460)],
        fill=(34, 148, 138, 255),
        outline=(18, 20, 26, 255),
        width=max(2, p(14)),
    )
    draw.rectangle(
        [p(548), p(492), p(818), p(820)],
        fill=(54, 62, 86, 255),
        outline=(18, 20, 26, 255),
        width=max(2, p(14)),
    )

    # 5. Cut-out cavity in the center-right showing pixel-exact grid underneath
    hole_x0, hole_y0, hole_x1, hole_y1 = p(430), p(420), p(694), p(684)
    draw.rectangle([hole_x0, hole_y0, hole_x1, hole_y1], fill=(20, 23, 30, 255))
    # Checkerboard inside cavity
    cell = max(4, p(33))
    for cy in range(hole_y0, hole_y1, cell):
        for cx in range(hole_x0, hole_x1, cell):
            if (((cx - hole_x0) // cell) + ((cy - hole_y0) // cell)) % 2 == 0:
                draw.rectangle(
                    [cx, cy, min(cx + cell, hole_x1), min(cy + cell, hole_y1)],
                    fill=(34, 39, 50, 255),
                )
    draw.rectangle(
        [hole_x0, hole_y0, hole_x1, hole_y1],
        outline=(56, 189, 248, 255),
        width=max(2, p(12)),
    )

    # 6. Popped-out precision edited patch (offset slightly down-right with crisp drop shadow)
    sh = p(22)
    px0, py0, px1, py1 = p(505), p(488), p(775), p(758)
    draw.rounded_rectangle(
        [px0 + sh, py0 + sh, px1 + sh, py1 + sh],
        radius=p(24),
        fill=(10, 12, 18, 175),
    )
    draw.rounded_rectangle(
        [px0, py0, px1, py1],
        radius=p(24),
        fill=(37, 99, 235, 255),
        outline=(147, 197, 253, 255),
        width=max(2, p(16)),
    )

    # Bright cyan inner pixel-grid & precision crosshair inside the popped patch
    cx_mid = (px0 + px1) // 2
    cy_mid = (py0 + py1) // 2
    arm = p(68)
    thick = max(2, p(18))
    draw.line([cx_mid - arm, cy_mid, cx_mid + arm, cy_mid], fill=(248, 250, 252, 255), width=thick)
    draw.line([cx_mid, cy_mid - arm, cx_mid, cy_mid + arm], fill=(248, 250, 252, 255), width=thick)
    dot = p(24)
    draw.ellipse(
        [cx_mid - dot, cy_mid - dot, cx_mid + dot, cy_mid + dot],
        fill=(251, 191, 36, 255),
        outline=(18, 20, 26, 255),
        width=max(1, p(8)),
    )

    # Corner registration brackets on the popped patch
    br = p(28)
    bw = max(2, p(10))
    for bx, by, sx, sy in (
        (px0 + p(24), py0 + p(24), 1, 1),
        (px1 - p(24), py0 + p(24), -1, 1),
        (px0 + p(24), py1 - p(24), 1, -1),
        (px1 - p(24), py1 - p(24), -1, -1),
    ):
        draw.line([bx, by, bx + sx * br, by], fill=(186, 230, 253, 255), width=bw)
        draw.line([bx, by, bx, by + sy * br], fill=(186, 230, 253, 255), width=bw)

    return img


def main() -> int:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    hi = render_comix_icon(1024)
    png_256 = hi.resize((256, 256), Image.Resampling.LANCZOS)
    png_path = ASSETS_DIR / "comix-fix.png"
    ico_path = ASSETS_DIR / "comix-fix.ico"

    png_256.save(png_path, format="PNG", optimize=True)
    ico_sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    hi.save(ico_path, format="ICO", sizes=ico_sizes)
    print(
        f"Wrote {png_path} ({png_path.stat().st_size} B) and "
        f"{ico_path} ({ico_path.stat().st_size} B)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
