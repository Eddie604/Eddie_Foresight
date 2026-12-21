import * as THREE from 'three';
import type { ThemeId } from '../../types/rinko';

/**
 * Generates a single filled, sculpted 3D lenticular crystal petal BufferGeometry
 * following the 6-fold interwoven Mobius crystal curve C_k(u).
 * Parameterized over u in [0, 1] (core root -> petal tip) and v in [-1, 1]
 * (petal breadth), with top & bottom crystal faces seamlessly joined at the rim.
 */
export function buildCrystalRibbonGeometry(
  k: number,
  theme: ThemeId,
  uSegments = 56,
  vSegments = 16
): THREE.BufferGeometry {
  const phi0 = (k * Math.PI) / 3;
  const sign = k % 2 === 0 ? 1 : -1;

  const rMin = 0.065;
  const rMax = theme === 'lunar' ? 0.92 : theme === 'aurora' ? 0.95 : 0.93;
  const maxWidth = theme === 'lunar' ? 0.34 : theme === 'aurora' ? 0.25 : 0.295;
  const swirl = theme === 'aurora' ? 0.34 : theme === 'lunar' ? 0.24 : 0.28;
  const zAmp = theme === 'aurora' ? 0.14 : theme === 'lunar' ? 0.09 : 0.11;
  const thicknessMax = theme === 'polar' ? 0.044 : theme === 'aurora' ? 0.036 : 0.04;

  const cols = vSegments + 1;
  const rows = uSegments + 1;
  const faceVerts = rows * cols;
  const totalVerts = faceVerts * 2;

  const positions = new Float32Array(totalVerts * 3);
  const uvs = new Float32Array(totalVerts * 2);
  const indices: number[] = [];

  for (let side = 0; side < 2; side++) {
    const faceSign = side === 0 ? 1 : -1;
    const baseOffset = side * faceVerts;

    for (let i = 0; i < rows; i++) {
      const u = i / uSegments;
      const r = rMin + (rMax - rMin) * Math.pow(Math.sin((Math.PI * 0.5) * u), 0.85);
      const angle = phi0 + swirl * Math.sin(Math.PI * u) * sign;
      const zSpine = zAmp * Math.sin(Math.PI * u) * sign;

      const cx = r * Math.cos(angle);
      const cy = r * Math.sin(angle);
      const cz = zSpine;

      // Tangent direction along petal spine in XY
      const uNext = Math.min(1, u + 0.01);
      const rN = rMin + (rMax - rMin) * Math.pow(Math.sin((Math.PI * 0.5) * uNext), 0.85);
      const aN = phi0 + swirl * Math.sin(Math.PI * uNext) * sign;
      const tx = rN * Math.cos(aN) - cx;
      const ty = rN * Math.sin(aN) - cy;
      const tLen = Math.hypot(tx, ty) || 1;
      const perpX = -ty / tLen;
      const perpY = tx / tLen;

      // Smooth lenticular petal width envelope
      const widthEnv = Math.sin(Math.PI * Math.pow(u, 0.68)) * (1 - 0.12 * u);
      const halfW = maxWidth * widthEnv;

      // Gentle Mobius twist along u
      const twist = 0.46 * (u - 0.3) * sign + 0.16;
      const cosT = Math.cos(twist);
      const sinT = Math.sin(twist);

      for (let j = 0; j < cols; j++) {
        const v = (j / vSegments) * 2 - 1; // [-1, 1]
        const cup = 0.045 * (1 - v * v);
        const thick = thicknessMax * Math.sin(Math.PI * u) * Math.sqrt(Math.max(0, 1 - v * v));

        const lateral = v * halfW;
        const normalOffset = faceSign * thick + cup;

        // Rotate local (lateral, normalOffset) by Mobius twist
        const px = cx + perpX * (lateral * cosT) + (tx / tLen) * (normalOffset * 0.12);
        const py = cy + perpY * (lateral * cosT) + (ty / tLen) * (normalOffset * 0.12);
        const pz = cz + lateral * sinT + normalOffset * cosT;

        const idx = baseOffset + i * cols + j;
        positions[idx * 3] = px;
        positions[idx * 3 + 1] = py;
        positions[idx * 3 + 2] = pz;

        uvs[idx * 2] = u;
        uvs[idx * 2 + 1] = (v + 1) * 0.5;
      }
    }
  }

  // Top & bottom surface triangles
  for (let i = 0; i < uSegments; i++) {
    for (let j = 0; j < vSegments; j++) {
      // Top face
      const a = i * cols + j;
      const b = (i + 1) * cols + j;
      const c = (i + 1) * cols + (j + 1);
      const d = i * cols + (j + 1);
      indices.push(a, b, d, b, c, d);

      // Bottom face (reversed winding)
      const a2 = faceVerts + a;
      const b2 = faceVerts + b;
      const c2 = faceVerts + c;
      const d2 = faceVerts + d;
      indices.push(a2, d2, b2, b2, d2, c2);
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geom.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geom.setIndex(indices);
  geom.computeVertexNormals();
  return geom;
}
