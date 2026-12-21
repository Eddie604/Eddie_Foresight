/**
 * Exact 6-curve parametric mathematical geometry for the Rinko emblem.
 * Reproduces the 6 overlapping continuous closed curves with C6 rotational symmetry,
 * shifted oval envelope (d = 43.4, a = 40.6, b(t) = 36.2 * (1 + 0.055 cos t)),
 * and delicate internal gossamer arc in a normalized 200x200 coordinate space.
 */

export interface CurveDeform {
  dOffset: number;
  aOffset: number;
  bOffset: number;
  rotOffsetDeg: number;
  waveAmp: number;
  wavePhase: number;
}

export const BASE_D = 43.4;
export const BASE_A = 40.6;
export const BASE_B = 36.2;
export const BASE_PHI0_DEG = 19;

interface Point2D {
  x: number;
  y: number;
}

/**
 * Samples N points around one closed curve in its canonical local frame
 * (centered along +X axis around origin (0,0) before rotation by phi_k).
 */
export function sampleCanonicalCurve(
  deform: CurveDeform,
  steps = 48
): Point2D[] {
  const d = BASE_D + deform.dOffset;
  const a = BASE_A + deform.aOffset;
  const bBase = BASE_B + deform.bOffset;
  const pts: Point2D[] = [];

  for (let i = 0; i < steps; i++) {
    const t = (i / steps) * Math.PI * 2;
    const cosT = Math.cos(t);
    const sinT = Math.sin(t);
    const b = bBase * (1 + 0.055 * cosT);
    let x = d + a * cosT;
    let y = b * sinT;

    if (deform.waveAmp !== 0) {
      // Orderly radial-normal wave propagating along the closed curve
      const r = Math.hypot(x, y) || 1;
      const w = deform.waveAmp * Math.sin(3 * t - deform.wavePhase);
      x += (x / r) * w;
      y += (y / r) * w;
    }

    pts.push({ x, y });
  }
  return pts;
}

/**
 * Converts a closed periodic point ring into a C2-smooth cubic Bezier SVG path.
 */
export function pointsToClosedBezierPath(pts: Point2D[]): string {
  const n = pts.length;
  if (n < 3) return '';
  const parts: string[] = [`M ${pts[0].x.toFixed(2)} ${pts[0].y.toFixed(2)}`];

  for (let i = 0; i < n; i++) {
    const p0 = pts[(i - 1 + n) % n];
    const p1 = pts[i];
    const p2 = pts[(i + 1) % n];
    const p3 = pts[(i + 2) % n];

    const cp1x = p1.x + (p2.x - p0.x) / 6;
    const cp1y = p1.y + (p2.y - p0.y) / 6;
    const cp2x = p2.x - (p3.x - p1.x) / 6;
    const cp2y = p2.y - (p3.y - p1.y) / 6;

    parts.push(
      `C ${cp1x.toFixed(2)} ${cp1y.toFixed(2)}, ${cp2x.toFixed(2)} ${cp2y.toFixed(2)}, ${p2.x.toFixed(2)} ${p2.y.toFixed(2)}`
    );
  }
  parts.push('Z');
  return parts.join(' ');
}

/**
 * Generates the delicate internal gossamer arc inside each lobe's outer crescent,
 * sweeping chirally from near the outer rim inward toward the overlap shoulder.
 */
export function buildInternalGossamerArc(deform: CurveDeform): string {
  const d = BASE_D + deform.dOffset;
  const a = BASE_A + deform.aOffset;
  const bBase = BASE_B + deform.bOffset;

  const evalPt = (t: number, scale = 1.0): Point2D => {
    const cosT = Math.cos(t);
    const b = bBase * (1 + 0.055 * cosT);
    return {
      x: (d + a * cosT) * scale,
      y: b * Math.sin(t) * scale,
    };
  };

  const p0 = evalPt(0.06, 0.985);
  const p1 = evalPt(-0.26, 0.89);
  const p2 = evalPt(-0.62, 0.80);
  const p3 = evalPt(-0.96, 0.72);

  return `M ${p0.x.toFixed(2)} ${p0.y.toFixed(2)} C ${p1.x.toFixed(2)} ${p1.y.toFixed(2)}, ${p2.x.toFixed(2)} ${p2.y.toFixed(2)}, ${p3.x.toFixed(2)} ${p3.y.toFixed(2)}`;
}

export const ZERO_DEFORM: CurveDeform = {
  dOffset: 0,
  aOffset: 0,
  bOffset: 0,
  rotOffsetDeg: 0,
  waveAmp: 0,
  wavePhase: 0,
};

export const CANONICAL_PATH = pointsToClosedBezierPath(
  sampleCanonicalCurve(ZERO_DEFORM, 48)
);
export const CANONICAL_ARC = buildInternalGossamerArc(ZERO_DEFORM);
