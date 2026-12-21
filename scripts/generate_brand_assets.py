"""Generate Rinko's parametric 6-curve overlapping SVG, PNG, and ICO brand assets.

Reproduces the exact 6-fold rotationally symmetric overlapping closed curves
(d=43.4, a=40.6, b(t)=36.2*(1+0.055 cos t), phi_k = 19 + 60*k deg) with pale
blue outlines, translucent periwinkle fills, delicate internal arcs, and a soft
white central micro-glow.
"""

from pathlib import Path
import math
import numpy as np
from PIL import Image, ImageDraw


BASE_D = 43.4
BASE_A = 40.6
BASE_B = 36.2
BASE_PHI0_DEG = 19.0


def sample_canonical_curve(steps: int = 64) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * math.pi, steps, endpoint=False)
    b = BASE_B * (1.0 + 0.055 * np.cos(t))
    x = BASE_D + BASE_A * np.cos(t)
    y = b * np.sin(t)
    return np.stack([x, y], axis=1)


def points_to_closed_bezier_svg(pts: np.ndarray) -> str:
    n = len(pts)
    parts = [f"M {pts[0, 0]:.2f} {pts[0, 1]:.2f}"]
    for i in range(n):
        p0 = pts[(i - 1) % n]
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        p3 = pts[(i + 2) % n]
        cp1 = p1 + (p2 - p0) / 6.0
        cp2 = p2 - (p3 - p1) / 6.0
        parts.append(
            f"C {cp1[0]:.2f} {cp1[1]:.2f}, {cp2[0]:.2f} {cp2[1]:.2f}, {p2[0]:.2f} {p2[1]:.2f}"
        )
    parts.append("Z")
    return " ".join(parts)


def internal_arc_svg() -> str:
    def pt(t: float, s: float):
        b = BASE_B * (1.0 + 0.055 * math.cos(t))
        return (BASE_D + BASE_A * math.cos(t)) * s, b * math.sin(t) * s

    p0 = pt(0.06, 0.985)
    p1 = pt(-0.26, 0.89)
    p2 = pt(-0.62, 0.80)
    p3 = pt(-0.96, 0.72)
    return (
        f"M {p0[0]:.2f} {p0[1]:.2f} "
        f"C {p1[0]:.2f} {p1[1]:.2f}, {p2[0]:.2f} {p2[1]:.2f}, {p3[0]:.2f} {p3[1]:.2f}"
    )


def build_svg(mode: str = "light", mini: bool = False) -> str:
    is_dark = mode == "dark"
    size = 64 if mini else 512
    sw = 2.15 if mini else 1.45
    uid = f"{mode}-{'mini' if mini else 'full'}"

    fill_stops = ["#8E9FF5", "#98B2F8", "#A8CEF9"] if is_dark else ["#8A9AE8", "#96ACF0", "#A9CEFA"]
    fill_ops = [0.22, 0.19, 0.16] if is_dark else [0.26, 0.23, 0.20]
    stroke_stops = ["#95A5F2", "#96BEF5", "#9CCAF8"] if is_dark else ["#8D9AE2", "#89ACEA", "#86B8EE"]
    stroke_ops = [0.60, 0.72, 0.84] if is_dark else [0.62, 0.72, 0.84]

    curve_d = points_to_closed_bezier_svg(sample_canonical_curve(48))
    arc_d = internal_arc_svg()

    lobes = []
    for k in range(6):
        deg = BASE_PHI0_DEG + k * 60.0
        arc_el = (
            ""
            if mini
            else f'<path d="{arc_d}" fill="none" stroke="#8EB6EA" stroke-opacity="{0.34 if is_dark else 0.38}" stroke-width="0.78" stroke-linecap="round"/>'
        )
        lobes.append(
            f'<g transform="rotate({deg:.1f})">'
            f'<path d="{curve_d}" fill="url(#rinko-fill-{uid})" stroke="url(#rinko-stroke-{uid})" stroke-width="{sw}" stroke-linejoin="round"/>'
            f"{arc_el}"
            f"</g>"
        )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200" width="{size}" height="{size}" fill="none">
  <defs>
    <linearGradient id="rinko-fill-{uid}" gradientUnits="userSpaceOnUse" x1="2" y1="0" x2="84" y2="0">
      <stop offset="0%" stop-color="{fill_stops[0]}" stop-opacity="{fill_ops[0]}"/>
      <stop offset="48%" stop-color="{fill_stops[1]}" stop-opacity="{fill_ops[1]}"/>
      <stop offset="100%" stop-color="{fill_stops[2]}" stop-opacity="{fill_ops[2]}"/>
    </linearGradient>
    <linearGradient id="rinko-stroke-{uid}" gradientUnits="userSpaceOnUse" x1="2" y1="0" x2="84" y2="0">
      <stop offset="0%" stop-color="{stroke_stops[0]}" stop-opacity="{stroke_ops[0]}"/>
      <stop offset="55%" stop-color="{stroke_stops[1]}" stop-opacity="{stroke_ops[1]}"/>
      <stop offset="100%" stop-color="{stroke_stops[2]}" stop-opacity="{stroke_ops[2]}"/>
    </linearGradient>
    <radialGradient id="rinko-cushion-{uid}" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="{'#8EA8F8' if is_dark else '#B5C6FA'}" stop-opacity="{0.34 if is_dark else 0.42}"/>
      <stop offset="55%" stop-color="{'#98B2F8' if is_dark else '#C6D4FC'}" stop-opacity="{0.14 if is_dark else 0.18}"/>
      <stop offset="100%" stop-color="#C6D4FC" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="rinko-core-{uid}" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#FFFFFF" stop-opacity="{0.96 if is_dark else 1.0}"/>
      <stop offset="24%" stop-color="#FFFFFF" stop-opacity="{0.82 if is_dark else 0.92}"/>
      <stop offset="50%" stop-color="{'#DCEBFF' if is_dark else '#EDF6FF'}" stop-opacity="{0.42 if is_dark else 0.56}"/>
      <stop offset="76%" stop-color="#D8E8FF" stop-opacity="{0.14 if is_dark else 0.18}"/>
      <stop offset="100%" stop-color="#D8E8FF" stop-opacity="0"/>
    </radialGradient>
  </defs>
  <circle cx="100" cy="100" r="28" fill="url(#rinko-cushion-{uid})"/>
  <g transform="translate(100 100)">
    {' '.join(lobes)}
  </g>
  <circle cx="100" cy="100" r="21" fill="url(#rinko-core-{uid})"/>
</svg>
"""


def render_png(size: int, mode: str = "light") -> Image.Image:
    """Render supersampled 4x transparent PNG matching the exact 6-curve SVG."""
    is_dark = mode == "dark"
    ss = size * 4
    img = Image.new("RGBA", (ss, ss), (0, 0, 0, 0))
    cx = cy = ss / 2.0
    scale = ss / 200.0

    yy, xx = np.mgrid[0:ss, 0:ss]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)

    # Inner lavender-blue cushion
    r_cush = 28.0 * scale
    d_cush = dist / r_cush
    cush_alpha = np.clip(np.exp(-d_cush * d_cush * 2.4) * (88 if is_dark else 108), 0, 255).astype(np.uint8)
    cush_col = (142, 168, 248) if is_dark else (181, 198, 250)
    cush_arr = np.zeros((ss, ss, 4), dtype=np.uint8)
    cush_arr[..., 0] = cush_col[0]
    cush_arr[..., 1] = cush_col[1]
    cush_arr[..., 2] = cush_col[2]
    cush_arr[..., 3] = cush_alpha
    img = Image.alpha_composite(img, Image.fromarray(cush_arr, "RGBA"))

    pts_local = sample_canonical_curve(180)
    fill_col = (150, 176, 246, 52 if is_dark else 60)
    stroke_col = (148, 184, 245, 200) if is_dark else (137, 172, 234, 204)
    arc_col = (142, 182, 234, 92 if is_dark else 104)
    sw = max(2, int(round(1.45 * scale)))
    sw_arc = max(1, int(round(0.75 * scale)))

    # Internal arc points
    ts_arc = np.linspace(0.06, -0.96, 40)
    s_arc = np.linspace(0.985, 0.72, 40)
    b_arc = BASE_B * (1.0 + 0.055 * np.cos(ts_arc))
    arc_local = np.stack([(BASE_D + BASE_A * np.cos(ts_arc)) * s_arc, b_arc * np.sin(ts_arc) * s_arc], axis=1)

    for k in range(6):
        rad = math.radians(BASE_PHI0_DEG + k * 60.0)
        ca, sa = math.cos(rad), math.sin(rad)
        rot = np.array([[ca, sa], [-sa, ca]])

        pts_w = pts_local @ rot * scale + np.array([cx, cy])
        arc_w = arc_local @ rot * scale + np.array([cx, cy])

        layer = Image.new("RGBA", (ss, ss), (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        poly = [(float(x), float(y)) for x, y in pts_w]
        draw.polygon(poly, fill=fill_col)
        draw.line(poly + [poly[0]], fill=stroke_col, width=sw, joint="curve")
        draw.line([(float(x), float(y)) for x, y in arc_w], fill=arc_col, width=sw_arc)
        img = Image.alpha_composite(img, layer)

    # Soft white center micro-glow
    r_core = 21.0 * scale
    d_core = dist / r_core
    core_alpha = np.clip(np.exp(-(d_core ** 2) * 3.8) * (245 if is_dark else 255), 0, 255).astype(np.uint8)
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
    print("Generated prototype-matched 6-curve Rinko brand assets.")


if __name__ == "__main__":
    main()
