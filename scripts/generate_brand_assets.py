"""Generate Rinko's original 6-petal interwoven crystal brand assets.

Outputs deterministic vector SVGs, supersampled transparent PNGs, and multi-size
Windows ICO files into both `frontend/public/` and `docs/brand/`.
"""

from pathlib import Path
import math
import numpy as np
from PIL import Image, ImageDraw


def petal_contour_3d(k: int, steps: int = 120):
    """Return 3D rim polygon & spine for filled crystal petal k (0..5)."""
    phi0 = k * math.pi / 3.0
    sign = 1.0 if k % 2 == 0 else -1.0
    u = np.linspace(0.0, 1.0, steps)

    r = 0.065 + 0.865 * (np.sin(0.5 * math.pi * u) ** 0.85)
    angle = phi0 + 0.28 * np.sin(math.pi * u) * sign
    z = 0.11 * np.sin(math.pi * u) * sign

    cx = r * np.cos(angle)
    cy = r * np.sin(angle)

    # Tangent in XY
    dx = np.gradient(cx)
    dy = np.gradient(cy)
    norm = np.hypot(dx, dy) + 1e-8
    px_dir = -dy / norm
    py_dir = dx / norm

    half_w = 0.295 * np.sin(math.pi * (u ** 0.68)) * (1.0 - 0.12 * u)
    twist = 0.46 * (u - 0.3) * sign + 0.16
    cos_t = np.cos(twist)
    sin_t = np.sin(twist)

    left = np.stack(
        [cx + px_dir * half_w * cos_t, cy + py_dir * half_w * cos_t, z + half_w * sin_t],
        axis=1,
    )
    right = np.stack(
        [cx - px_dir * half_w * cos_t, cy - py_dir * half_w * cos_t, z - half_w * sin_t],
        axis=1,
    )
    spine = np.stack([cx, cy, z], axis=1)
    poly3 = np.concatenate([left, right[::-1]], axis=0)

    # Camera tilt
    tilt_x, tilt_y = 0.32, -0.16
    cy_r, sy_r = math.cos(tilt_y), math.sin(tilt_y)
    cx_r, sx_r = math.cos(tilt_x), math.sin(tilt_x)

    def tilt(pts):
        x1 = pts[:, 0] * cy_r + pts[:, 2] * sy_r
        z1 = -pts[:, 0] * sy_r + pts[:, 2] * cy_r
        y2 = pts[:, 1] * cx_r - z1 * sx_r
        z2 = pts[:, 1] * sx_r + z1 * cx_r
        return np.stack([x1, y2, z2], axis=1)

    poly3_t = tilt(poly3)
    spine_t = tilt(spine)
    return poly3_t, spine_t, float(np.mean(poly3_t[:, 2]))


def project_2d(pts3: np.ndarray, cx: float, cy: float, scale: float) -> np.ndarray:
    cam_d = 4.15
    persp = cam_d / (cam_d - pts3[:, 2])
    return np.stack([cx + pts3[:, 0] * scale * persp, cy + pts3[:, 1] * scale * persp], axis=1)


def svg_path(pts: np.ndarray, close: bool = True) -> str:
    parts = [f"M {pts[0, 0]:.2f} {pts[0, 1]:.2f}"]
    for i in range(1, len(pts)):
        parts.append(f"L {pts[i, 0]:.2f} {pts[i, 1]:.2f}")
    if close:
        parts.append("Z")
    return " ".join(parts)


def build_svg(mode: str = "light", mini: bool = False) -> str:
    size = 64 if mini else 512
    cx = cy = size / 2.0
    scale = size * (0.43 if mini else 0.44)
    steps = 44 if mini else 90

    if mode == "dark":
        c1, c2, c3 = "#C6D8FF", "#91ACFF", "#B4A1FA"
        edge = "#EFF5FF"
        core_inner, core_mid, core_outer = "#FFFFFF", "#CFE0FF", "#91ACFF"
    else:
        c1, c2, c3 = "#8DA6FF", "#647DE8", "#ADA0E8"
        edge = "#FFFFFF" if not mini else "#536CD8"
        core_inner, core_mid, core_outer = "#FFFFFF", "#B9CDFF", "#647DE8"

    petals = []
    for k in range(6):
        p3, s3, avg_z = petal_contour_3d(k, steps=steps)
        petals.append((avg_z, k, project_2d(p3, cx, cy, scale), project_2d(s3, cx, cy, scale)))
    petals.sort(key=lambda item: item[0])

    fill_op_a = 0.78 if mini else 0.52
    fill_op_b = 0.62 if mini else 0.34
    defs = f"""<defs>
    <radialGradient id="rinko-core-{mode}-{int(mini)}" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="{core_inner}" stop-opacity="0.98"/>
      <stop offset="32%" stop-color="{core_mid}" stop-opacity="0.72"/>
      <stop offset="72%" stop-color="{core_outer}" stop-opacity="0.22"/>
      <stop offset="100%" stop-color="{core_outer}" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="rinko-g0-{mode}-{int(mini)}" x1="15%" y1="10%" x2="85%" y2="90%">
      <stop offset="0%" stop-color="{c1}" stop-opacity="{fill_op_a}"/>
      <stop offset="52%" stop-color="{c2}" stop-opacity="{fill_op_b}"/>
      <stop offset="100%" stop-color="{c3}" stop-opacity="{fill_op_a}"/>
    </linearGradient>
    <linearGradient id="rinko-g1-{mode}-{int(mini)}" x1="85%" y1="15%" x2="15%" y2="85%">
      <stop offset="0%" stop-color="{c3}" stop-opacity="{fill_op_a}"/>
      <stop offset="50%" stop-color="{c1}" stop-opacity="{fill_op_b}"/>
      <stop offset="100%" stop-color="{c2}" stop-opacity="{fill_op_a}"/>
    </linearGradient>
  </defs>"""

    body = []
    halo_r = size * 0.25
    core_r = size * (0.12 if mini else 0.095)
    body.append(
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{halo_r:.1f}" fill="url(#rinko-core-{mode}-{int(mini)})"/>'
    )

    sw_edge = 1.15 if mini else 1.8
    sw_spine = 0.65 if mini else 1.05
    for idx, (_, k, poly, spine) in enumerate(petals):
        grad = f"url(#rinko-g{k % 2}-{mode}-{int(mini)})"
        depth_op = (0.82 if mini else 0.72) + (0.16 if mini else 0.26) * (idx / 5.0)
        d_poly = svg_path(poly, close=True)
        d_spine = svg_path(spine, close=False)
        body.append(
            f'<g opacity="{depth_op:.2f}">'
            f'<path d="{d_poly}" fill="{grad}" stroke="{edge}" stroke-opacity="{0.75 if mini else 0.86}" stroke-width="{sw_edge}"/>'
            f'<path d="{d_spine}" fill="none" stroke="#FFFFFF" stroke-opacity="0.45" stroke-width="{sw_spine}" stroke-linecap="round"/>'
            f"</g>"
        )

    body.append(
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{core_r:.1f}" fill="url(#rinko-core-{mode}-{int(mini)})"/>'
    )
    body.append(
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{core_r * 0.36:.1f}" fill="#FFFFFF" fill-opacity="0.95"/>'
    )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" fill="none">\n'
        f"  {defs}\n  " + "\n  ".join(body) + "\n</svg>\n"
    )


def render_png(size: int, mode: str = "light") -> Image.Image:
    """Render supersampled 4x filled translucent crystal emblem and downsample cleanly."""
    ss = size * 4
    img = Image.new("RGBA", (ss, ss), (0, 0, 0, 0))
    cx = cy = ss / 2.0
    scale = ss * 0.44

    if mode == "dark":
        c_front = (145, 172, 255)
        c_sec = (180, 161, 250)
        c_edge = (238, 246, 255)
        c_core = (225, 240, 255)
    else:
        c_front = (100, 125, 232)
        c_sec = (173, 160, 232)
        c_edge = (255, 255, 255)
        c_core = (195, 218, 255)

    yy, xx = np.mgrid[0:ss, 0:ss]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (ss * 0.25)
    glow_alpha = np.clip(np.exp(-dist * dist * 2.5) * 185, 0, 255).astype(np.uint8)
    glow_arr = np.zeros((ss, ss, 4), dtype=np.uint8)
    glow_arr[..., 0] = c_core[0]
    glow_arr[..., 1] = c_core[1]
    glow_arr[..., 2] = c_core[2]
    glow_arr[..., 3] = glow_alpha
    img = Image.alpha_composite(img, Image.fromarray(glow_arr, "RGBA"))

    petals = []
    for k in range(6):
        p3, s3, avg_z = petal_contour_3d(k, steps=110)
        petals.append((avg_z, k, project_2d(p3, cx, cy, scale), project_2d(s3, cx, cy, scale)))
    petals.sort(key=lambda item: item[0])

    for idx, (_, k, poly, spine) in enumerate(petals):
        layer = Image.new("RGBA", (ss, ss), (0, 0, 0, 0))
        ldraw = ImageDraw.Draw(layer)
        base = c_front if k % 2 == 0 else c_sec
        fill_alpha = int(102 + 54 * (idx / 5.0))
        edge_alpha = int(190 + 55 * (idx / 5.0))
        pts_list = [(float(x), float(y)) for x, y in poly]
        ldraw.polygon(pts_list, fill=(*base, fill_alpha))
        ldraw.line(pts_list + [pts_list[0]], fill=(*c_edge, edge_alpha), width=max(2, int(ss * 0.0044)))
        spine_list = [(float(x), float(y)) for x, y in spine]
        ldraw.line(spine_list, fill=(255, 255, 255, 115), width=max(1, int(ss * 0.0024)))
        img = Image.alpha_composite(img, layer)

    core_alpha = np.clip(np.exp(-(dist * 3.6) ** 2) * 242, 0, 255).astype(np.uint8)
    core_arr = np.zeros((ss, ss, 4), dtype=np.uint8)
    core_arr[..., 0] = 255
    core_arr[..., 1] = 255
    core_arr[..., 2] = 255
    core_arr[..., 3] = core_alpha
    img = Image.alpha_composite(img, Image.fromarray(core_arr, "RGBA"))

    return img.resize((size, size), Image.Resampling.LANCZOS)


def main():
    root = Path(__file__).resolve().parent.parent
    pub = root / "frontend" / "public"
    pub_brand = pub / "brand"
    docs_brand = root / "docs" / "brand"
    for d in (pub, pub_brand, docs_brand):
        d.mkdir(parents=True, exist_ok=True)

    light_svg = build_svg("light", mini=False)
    dark_svg = build_svg("dark", mini=False)
    mini_svg = build_svg("light", mini=True)

    (pub / "icon.svg").write_text(mini_svg, encoding="utf-8")
    (pub_brand / "rinko-emblem-light.svg").write_text(light_svg, encoding="utf-8")
    (pub_brand / "rinko-emblem-dark.svg").write_text(dark_svg, encoding="utf-8")
    (pub_brand / "rinko-mark-mini.svg").write_text(mini_svg, encoding="utf-8")

    (docs_brand / "rinko-emblem-light.svg").write_text(light_svg, encoding="utf-8")
    (docs_brand / "rinko-emblem-dark.svg").write_text(dark_svg, encoding="utf-8")
    (docs_brand / "rinko-mark-mini.svg").write_text(mini_svg, encoding="utf-8")

    png_light_512 = render_png(512, "light")
    png_dark_512 = render_png(512, "dark")
    png_256 = render_png(256, "light")
    png_128 = render_png(128, "light")

    png_light_512.save(docs_brand / "rinko-emblem-light-512.png")
    png_dark_512.save(docs_brand / "rinko-emblem-dark-512.png")
    png_256.save(docs_brand / "rinko-emblem-256.png")
    png_128.save(docs_brand / "rinko-emblem-128.png")

    ico_sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    png_light_512.save(pub / "favicon.ico", format="ICO", sizes=ico_sizes)
    png_light_512.save(docs_brand / "rinko.ico", format="ICO", sizes=ico_sizes)
    print("Regenerated filled crystal Rinko brand assets cleanly.")


if __name__ == "__main__":
    main()
