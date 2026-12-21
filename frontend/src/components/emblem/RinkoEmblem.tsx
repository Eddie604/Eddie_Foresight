import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import type { ColorMode, EmblemQuality, EmblemState, ThemeId } from '../../types/rinko';
import { buildCrystalRibbonGeometry } from './rinkoGeometry';
import { RinkoEmblemSvg } from './RinkoEmblemSvg';

interface Props {
  theme: ThemeId;
  mode: ColorMode;
  state: EmblemState;
  quality: EmblemQuality;
  reducedMotion: boolean;
  size?: number;
}

const PETAL_VERTEX_SHADER = `
  varying vec3 vNormalView;
  varying vec3 vViewPos;
  varying vec2 vUv;
  uniform float uExtend;

  void main() {
    vUv = uv;
    vec3 pos = position;
    vec2 radialDir = length(pos.xy) > 0.001 ? normalize(pos.xy) : vec2(0.0);
    pos.xy += radialDir * uExtend * smoothstep(0.1, 0.9, uv.x);
    vec4 mvPosition = modelViewMatrix * vec4(pos, 1.0);
    vViewPos = -mvPosition.xyz;
    vNormalView = normalize(normalMatrix * normal);
    gl_Position = projectionMatrix * mvPosition;
  }
`;

const PETAL_FRAGMENT_SHADER = `
  varying vec3 vNormalView;
  varying vec3 vViewPos;
  varying vec2 vUv;

  uniform vec3 uColorPrimary;
  uniform vec3 uColorSecondary;
  uniform vec3 uColorEdge;
  uniform float uOpacity;
  uniform float uTime;
  uniform float uCaustic;
  uniform float uDim;

  void main() {
    vec3 N = normalize(vNormalView);
    if (!gl_FrontFacing) N = -N;
    vec3 V = normalize(vViewPos);

    float ndotv = clamp(abs(dot(N, V)), 0.0, 1.0);
    float fresnel = pow(1.0 - ndotv, 2.2);

    // Subtle edge-rim proximity along petal breadth vUv.y in [0, 1]
    float edgeMask = pow(abs(vUv.y - 0.5) * 2.0, 2.4);

    // Studio key + fill specular highlights
    vec3 L1 = normalize(vec3(0.55, 0.85, 0.95));
    vec3 L2 = normalize(vec3(-0.7, -0.35, 0.65));
    float spec1 = pow(max(dot(N, normalize(L1 + V)), 0.0), 36.0);
    float spec2 = pow(max(dot(N, normalize(L2 + V)), 0.0), 18.0);

    // Frosted optical dispersion gradient from inner core to petal tip
    float disp = 0.5 + 0.5 * sin(vUv.x * 3.14159 + vUv.y * 2.1 + uTime * 0.35);
    vec3 bodyColor = mix(uColorPrimary, uColorSecondary, disp * 0.62);

    // Soft inner-core glow transmitted through crystal root
    float rootGlow = (1.0 - smoothstep(0.0, 0.55, vUv.x)) * 0.35;

    // Travelling caustic highlight during result generation
    float pulse = exp(-pow(fract(vUv.x - uTime * 0.65) - 0.5, 2.0) * 28.0) * uCaustic;

    vec3 color = mix(bodyColor, uColorEdge, clamp(fresnel * 0.68 + edgeMask * 0.38 + rootGlow, 0.0, 1.0));
    color += uColorEdge * (spec1 * 0.68 + spec2 * 0.28 + pulse * 0.65);
    color *= uDim;

    // Translucent frosted lamina alpha: soft interior + crisp edge rim
    float alpha = clamp(
      uOpacity * (0.26 + fresnel * 0.44 + edgeMask * 0.22 + spec1 * 0.25 + pulse * 0.28),
      0.0,
      0.92
    );
    gl_FragColor = vec4(color, alpha);
  }
`;

const CORE_VERTEX_SHADER = `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const CORE_FRAGMENT_SHADER = `
  varying vec2 vUv;
  uniform vec3 uCoreColor;
  uniform vec3 uHaloColor;
  uniform float uPulse;
  uniform float uDim;

  void main() {
    float d = length(vUv - 0.5) * 2.0;
    float inner = exp(-d * d * 24.0);
    float mid = exp(-d * d * 6.2);
    float outer = exp(-d * d * 2.4) * (1.0 - smoothstep(0.7, 1.0, d));

    vec3 col = mix(uHaloColor, uCoreColor, clamp(inner * 1.25 + mid * 0.35, 0.0, 1.0));
    col *= uDim;
    float alpha = clamp((inner * 0.92 + mid * 0.46 + outer * 0.22) * uPulse, 0.0, 1.0);
    gl_FragColor = vec4(col, alpha);
  }
`;

function themePalette(theme: ThemeId, mode: ColorMode) {
  if (theme === 'aurora') {
    return mode === 'dark'
      ? { primary: '#83CCED', secondary: '#AC9BF5', edge: '#E6F5FF', core: '#F5FBFF', halo: '#83CCED' }
      : { primary: '#397FAD', secondary: '#8278D3', edge: '#FFFFFF', core: '#FFFFFF', halo: '#68ADD4' };
  }
  if (theme === 'lunar') {
    return mode === 'dark'
      ? { primary: '#C6A8E4', secondary: '#E1AEC5', edge: '#F8F0FC', core: '#FDF9FF', halo: '#C6A8E4' }
      : { primary: '#9276AF', secondary: '#D6A4B7', edge: '#FFFFFF', core: '#FFFFFF', halo: '#B99FD4' };
  }
  return mode === 'dark'
    ? { primary: '#91ACFF', secondary: '#B4A1FA', edge: '#EFF5FF', core: '#F5F9FF', halo: '#91ACFF' }
    : { primary: '#647DE8', secondary: '#ADA0E8', edge: '#FFFFFF', core: '#FFFFFF', halo: '#91ACFF' };
}

function canUseWebGL(): boolean {
  try {
    const canvas = document.createElement('canvas');
    return !!(
      window.WebGLRenderingContext &&
      (canvas.getContext('webgl2') || canvas.getContext('webgl'))
    );
  } catch {
    return false;
  }
}

export const RinkoEmblem: React.FC<Props> = ({
  theme,
  mode,
  state,
  quality,
  reducedMotion,
  size = 170,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const stateRef = useRef<EmblemState>(state);
  const reducedRef = useRef<boolean>(reducedMotion);
  const [webglOk, setWebglOk] = useState<boolean>(() =>
    quality === 'svg' || quality === 'off' ? false : canUseWebGL()
  );

  useEffect(() => {
    stateRef.current = state;
  }, [state]);

  useEffect(() => {
    reducedRef.current = reducedMotion;
  }, [reducedMotion]);

  useEffect(() => {
    if (quality === 'svg' || quality === 'off') {
      setWebglOk(false);
      return;
    }
    setWebglOk(canUseWebGL());
  }, [quality]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container || !webglOk || quality === 'svg' || quality === 'off') return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        alpha: true,
        antialias: quality === 'high',
        powerPreference: 'low-power',
      });
    } catch {
      setWebglOk(false);
      return;
    }

    const dpr = Math.min(window.devicePixelRatio || 1, quality === 'high' ? 2 : 1.25);
    renderer.setPixelRatio(dpr);
    renderer.setSize(size, size);
    renderer.setClearColor(0x000000, 0);
    container.replaceChildren(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 20);
    camera.position.set(0, 0, 4.15);

    const rootGroup = new THREE.Group();
    rootGroup.rotation.set(0.32, -0.16, 0);
    scene.add(rootGroup);

    const pal = themePalette(theme, mode);
    const petalUniforms = {
      uColorPrimary: { value: new THREE.Color(pal.primary) },
      uColorSecondary: { value: new THREE.Color(pal.secondary) },
      uColorEdge: { value: new THREE.Color(pal.edge) },
      uOpacity: { value: mode === 'dark' ? 0.9 : 0.86 },
      uTime: { value: 0 },
      uExtend: { value: 0 },
      uCaustic: { value: 0 },
      uDim: { value: 1 },
    };

    const petalMat = new THREE.ShaderMaterial({
      vertexShader: PETAL_VERTEX_SHADER,
      fragmentShader: PETAL_FRAGMENT_SHADER,
      uniforms: petalUniforms,
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
    });

    const uSegs = quality === 'high' ? 52 : 32;
    const vSegs = quality === 'high' ? 14 : 10;
    const geometries: THREE.BufferGeometry[] = [];
    const materials: THREE.Material[] = [petalMat];

    for (let k = 0; k < 6; k++) {
      const geom = buildCrystalRibbonGeometry(k, theme, uSegs, vSegs);
      geometries.push(geom);
      const mesh = new THREE.Mesh(geom, petalMat);
      mesh.renderOrder = k;
      rootGroup.add(mesh);
    }

    // Cosmic Aurora subtle inclined orbital ring
    if (theme === 'aurora') {
      const ringGeom = new THREE.TorusGeometry(0.98, 0.005, 8, 96);
      const ringMat = new THREE.MeshBasicMaterial({
        color: pal.primary,
        transparent: true,
        opacity: 0.28,
      });
      geometries.push(ringGeom);
      materials.push(ringMat);
      const ring = new THREE.Mesh(ringGeom, ringMat);
      ring.rotation.set(Math.PI * 0.36, Math.PI * 0.14, 0);
      rootGroup.add(ring);
    }

    // Soft volumetric radial core glow billboard (zero hard sphere edge)
    const coreUniforms = {
      uCoreColor: { value: new THREE.Color(pal.core) },
      uHaloColor: { value: new THREE.Color(pal.halo) },
      uPulse: { value: 1.0 },
      uDim: { value: 1.0 },
    };
    const coreMat = new THREE.ShaderMaterial({
      vertexShader: CORE_VERTEX_SHADER,
      fragmentShader: CORE_FRAGMENT_SHADER,
      uniforms: coreUniforms,
      transparent: true,
      depthWrite: false,
    });
    const coreGeom = new THREE.PlaneGeometry(0.96, 0.96);
    geometries.push(coreGeom);
    materials.push(coreMat);
    const coreBillboard = new THREE.Mesh(coreGeom, coreMat);
    coreBillboard.renderOrder = 10;
    scene.add(coreBillboard);

    let visible = !document.hidden;
    let inViewport = true;
    let rafId = 0;
    const clock = new THREE.Clock();

    let curRotSpeed = 0.08;
    let curExtend = 0;
    let curCaustic = 0;
    let curCoreScale = 1;
    let curDim = 1;

    const renderFrame = () => {
      if (!visible || !inViewport) {
        rafId = 0;
        return;
      }
      const dt = Math.min(clock.getDelta(), 0.05);
      const t = clock.elapsedTime;
      const st = stateRef.current;
      const rm = reducedRef.current;

      const targetRotSpeed =
        st === 'computing'
          ? 0.65
          : st === 'generating'
            ? 0.4
            : st === 'waiting' || st === 'error'
              ? 0.015
              : 0.08;
      const targetExtend = st === 'observing' ? 0.12 : st === 'verified' ? 0.04 : 0.0;
      const targetCaustic = st === 'generating' ? 1.0 : st === 'verified' ? 0.42 : 0.0;
      const targetCoreScale =
        st === 'input' ? 0.82 : st === 'verified' ? 1.2 : st === 'error' ? 0.72 : 1.0;
      const targetDim = st === 'error' ? 0.56 : 1.0;

      const lerp = rm ? 1 : 1 - Math.exp(-dt * 4.5);
      curRotSpeed += (targetRotSpeed - curRotSpeed) * lerp;
      curExtend += (targetExtend - curExtend) * lerp;
      curCaustic += (targetCaustic - curCaustic) * lerp;
      curCoreScale += (targetCoreScale - curCoreScale) * lerp;
      curDim += (targetDim - curDim) * lerp;

      petalUniforms.uTime.value = rm ? 0 : t;
      petalUniforms.uExtend.value = curExtend;
      petalUniforms.uCaustic.value = curCaustic;
      petalUniforms.uDim.value = curDim;

      if (!rm) {
        rootGroup.rotation.z += dt * curRotSpeed;
        rootGroup.rotation.x = 0.32 + Math.sin(t * 0.4) * 0.045;
        rootGroup.rotation.y = -0.16 + Math.cos(t * 0.33) * 0.045;
        const breathe = 1 + Math.sin(t * 0.82) * (st === 'waiting' ? 0.008 : 0.02);
        rootGroup.scale.setScalar(breathe);
      }

      coreBillboard.scale.setScalar(curCoreScale * (1 + (rm ? 0 : Math.sin(t * 1.3) * 0.04)));
      coreUniforms.uPulse.value = st === 'verified' ? 1.15 : 1.0;
      coreUniforms.uDim.value = curDim;
      coreUniforms.uCoreColor.value.set(st === 'error' ? '#E2A25E' : pal.core);

      renderer.render(scene, camera);

      if (!rm) {
        rafId = window.requestAnimationFrame(renderFrame);
      }
    };

    const startLoop = () => {
      if (!rafId && visible && inViewport) {
        clock.getDelta();
        rafId = window.requestAnimationFrame(renderFrame);
      }
    };

    const onVisibility = () => {
      visible = !document.hidden;
      if (visible) startLoop();
    };

    const observer = new IntersectionObserver(
      (entries) => {
        inViewport = entries[0]?.isIntersecting ?? true;
        if (inViewport) startLoop();
      },
      { threshold: 0.05 }
    );
    observer.observe(container);
    document.addEventListener('visibilitychange', onVisibility);

    renderFrame();

    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
      document.removeEventListener('visibilitychange', onVisibility);
      observer.disconnect();
      geometries.forEach((g) => g.dispose());
      materials.forEach((m) => m.dispose());
      renderer.dispose();
    };
  }, [theme, mode, quality, size, webglOk, reducedMotion]);

  if (quality === 'off') {
    return (
      <RinkoEmblemSvg
        theme={theme}
        mode={mode}
        state={state}
        size={size}
        reducedMotion={true}
      />
    );
  }

  if (!webglOk || quality === 'svg') {
    return (
      <RinkoEmblemSvg
        theme={theme}
        mode={mode}
        state={state}
        size={size}
        reducedMotion={reducedMotion}
      />
    );
  }

  return (
    <div
      ref={containerRef}
      style={{ width: size, height: size }}
      className="relative flex items-center justify-center select-none"
      aria-label={`凛子 Rinko 立体标志 · 当前状态：${state}`}
      role="img"
    />
  );
};
