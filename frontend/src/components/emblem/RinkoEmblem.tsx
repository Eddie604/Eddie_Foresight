import React, { useEffect, useId, useRef } from 'react';
import type { ColorMode, EmblemQuality, EmblemState, ThemeId } from '../../types/rinko';
import {
  BASE_PHI0_DEG,
  CANONICAL_ARC,
  CANONICAL_PATH,
  buildInternalGossamerArc,
  pointsToClosedBezierPath,
  sampleCanonicalCurve,
  type CurveDeform,
} from './rinkoCurveMath';

interface Props {
  theme?: ThemeId;
  mode: ColorMode;
  state: EmblemState;
  quality?: EmblemQuality;
  reducedMotion?: boolean;
  size?: number;
  compact?: boolean;
}

type CanonicalState = 'idle' | 'thinking' | 'computing' | 'learning' | 'completed' | 'error';

function normalizeState(s: EmblemState): CanonicalState {
  switch (s) {
    case 'thinking':
    case 'input':
      return 'thinking';
    case 'computing':
    case 'generating':
      return 'computing';
    case 'learning':
    case 'observing':
      return 'learning';
    case 'completed':
    case 'verified':
      return 'completed';
    case 'error':
      return 'error';
    case 'idle':
    case 'waiting':
    default:
      return 'idle';
  }
}

export const RinkoEmblem: React.FC<Props> = ({
  mode,
  state,
  quality = 'high',
  reducedMotion = false,
  size = 172,
  compact = false,
}) => {
  const uid = useId().replace(/:/g, '');
  const containerRef = useRef<HTMLDivElement | null>(null);
  const rootGroupRef = useRef<SVGGElement | null>(null);
  const lobeGroupRefs = useRef<Array<SVGGElement | null>>([]);
  const lobePathRefs = useRef<Array<SVGPathElement | null>>([]);
  const lobeArcRefs = useRef<Array<SVGPathElement | null>>([]);
  const coreGlowRef = useRef<SVGCircleElement | null>(null);

  const stateRef = useRef<CanonicalState>(normalizeState(state));
  const reducedRef = useRef<boolean>(reducedMotion || quality === 'svg' || quality === 'off');
  const qualityRef = useRef<EmblemQuality>(quality);

  useEffect(() => {
    stateRef.current = normalizeState(state);
  }, [state]);

  useEffect(() => {
    reducedRef.current = reducedMotion || quality === 'svg' || quality === 'off';
    qualityRef.current = quality;
  }, [reducedMotion, quality]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const steps = compact ? 32 : 48;
    const lobeDeforms: CurveDeform[] = Array.from({ length: 6 }, () => ({
      dOffset: 0,
      aOffset: 0,
      bOffset: 0,
      rotOffsetDeg: 0,
      waveAmp: 0,
      wavePhase: 0,
    }));

    let curBreath = 1.0;
    let curSway = 0.0;
    let curGlowScale = 1.0;
    let curGlowOpacity = 1.0;
    let lastTime = performance.now();
    let elapsed = 0;
    let visible = !document.hidden;
    let inViewport = true;
    let rafId = 0;

    const applyStaticReset = () => {
      if (rootGroupRef.current) {
        rootGroupRef.current.setAttribute('transform', 'translate(100 100) scale(1) rotate(0)');
      }
      for (let k = 0; k < 6; k++) {
        const g = lobeGroupRefs.current[k];
        const p = lobePathRefs.current[k];
        const a = lobeArcRefs.current[k];
        if (g) g.setAttribute('transform', `rotate(${BASE_PHI0_DEG + k * 60})`);
        if (p) {
          p.setAttribute('d', CANONICAL_PATH);
          p.style.strokeOpacity = '1';
        }
        if (a) a.setAttribute('d', CANONICAL_ARC);
      }
      if (coreGlowRef.current) {
        coreGlowRef.current.setAttribute('transform', 'translate(100 100) scale(1)');
        coreGlowRef.current.style.opacity = '1';
      }
    };

    const tick = (now: number) => {
      if (!visible || !inViewport) {
        rafId = 0;
        return;
      }

      const dt = Math.min((now - lastTime) / 1000, 0.05);
      lastTime = now;

      if (reducedRef.current) {
        applyStaticReset();
        rafId = 0;
        return;
      }

      const lowFreq = qualityRef.current === 'low';
      elapsed += dt * (lowFreq ? 0.75 : 1.0);
      const t = elapsed;
      const st = stateRef.current;
      const lerp = 1 - Math.exp(-dt * 3.6);

      // Restrained global breathing & micro-sway
      const targetBreath =
        st === 'idle'
          ? 1 + 0.016 * Math.sin(t * 0.87)
          : st === 'learning'
            ? 1 + 0.018 * Math.sin(t * 1.42)
            : 1 + 0.008 * Math.sin(t * 0.9);
      const targetSway = st === 'idle' ? 1.1 * Math.sin(t * 0.45) : 0;

      curBreath += (targetBreath - curBreath) * lerp;
      curSway += (targetSway - curSway) * lerp;

      if (rootGroupRef.current) {
        rootGroupRef.current.setAttribute(
          'transform',
          `translate(100 100) scale(${curBreath.toFixed(4)}) rotate(${curSway.toFixed(3)})`
        );
      }

      const targetGlowScale =
        st === 'thinking'
          ? 0.94 + 0.08 * Math.sin(t * 1.45)
          : st === 'completed'
            ? 1.08
            : st === 'error'
              ? 0.85
              : 0.95 + 0.05 * Math.sin(t * 0.87);
      const targetGlowOp =
        st === 'idle'
          ? 0.92 + 0.08 * Math.sin(t * 0.87)
          : st === 'error'
            ? 0.65
            : 0.96 + 0.04 * Math.sin(t * 1.5);

      curGlowScale += (targetGlowScale - curGlowScale) * lerp;
      curGlowOpacity += (targetGlowOp - curGlowOpacity) * lerp;

      if (coreGlowRef.current) {
        coreGlowRef.current.setAttribute(
          'transform',
          `translate(100 100) scale(${curGlowScale.toFixed(4)})`
        );
        coreGlowRef.current.style.opacity = curGlowOpacity.toFixed(3);
      }

      // Per-curve smooth parametric deformation
      for (let k = 0; k < 6; k++) {
        const phase = (k * Math.PI) / 3;
        let tD = 0;
        let tA = 0;
        let tB = 0;
        let tRot = 0;
        let tWaveAmp = 0;
        let tWavePhase = 0;
        let strokeOp = 1.0;

        if (st === 'thinking') {
          tA = 1.45 * Math.sin(1.45 * t + phase);
          tB = -1.15 * Math.sin(1.45 * t + phase);
          tRot = 1.6 * Math.cos(1.1 * t + phase);
        } else if (st === 'computing') {
          tWaveAmp = compact ? 0.65 : 1.35;
          tWavePhase = 2.6 * t - phase;
          strokeOp = 0.78 + 0.22 * (0.5 + 0.5 * Math.sin(2.6 * t - phase));
        } else if (st === 'learning') {
          const s = 0.5 - 0.5 * Math.cos(1.42 * t);
          tD = 2.6 * s;
          tB = 1.9 * Math.sin(1.42 * t);
        }

        const cur = lobeDeforms[k];
        cur.dOffset += (tD - cur.dOffset) * lerp;
        cur.aOffset += (tA - cur.aOffset) * lerp;
        cur.bOffset += (tB - cur.bOffset) * lerp;
        cur.rotOffsetDeg += (tRot - cur.rotOffsetDeg) * lerp;
        cur.waveAmp += (tWaveAmp - cur.waveAmp) * lerp;
        cur.wavePhase = tWavePhase;

        const g = lobeGroupRefs.current[k];
        const p = lobePathRefs.current[k];
        const a = lobeArcRefs.current[k];

        if (g) {
          g.setAttribute('transform', `rotate(${(BASE_PHI0_DEG + k * 60 + cur.rotOffsetDeg).toFixed(3)})`);
        }

        const needsPathRebuild =
          Math.abs(cur.dOffset) > 0.015 ||
          Math.abs(cur.aOffset) > 0.015 ||
          Math.abs(cur.bOffset) > 0.015 ||
          Math.abs(cur.waveAmp) > 0.015;

        if (p) {
          p.setAttribute(
            'd',
            needsPathRebuild
              ? pointsToClosedBezierPath(sampleCanonicalCurve(cur, steps))
              : CANONICAL_PATH
          );
          p.style.strokeOpacity = strokeOp.toFixed(3);
        }
        if (a && !compact) {
          a.setAttribute(
            'd',
            needsPathRebuild ? buildInternalGossamerArc(cur) : CANONICAL_ARC
          );
        }
      }

      rafId = window.requestAnimationFrame(tick);
    };

    const startLoop = () => {
      if (reducedRef.current) {
        applyStaticReset();
        return;
      }
      if (!rafId && visible && inViewport) {
        lastTime = performance.now();
        rafId = window.requestAnimationFrame(tick);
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
    startLoop();

    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
      document.removeEventListener('visibilitychange', onVisibility);
      observer.disconnect();
    };
  }, [compact, reducedMotion, quality]);

  const isDark = mode === 'dark';
  const isError = state === 'error';
  const strokeWidth = compact ? 2.15 : 1.45;

  const fillStops = isDark
    ? ['#8E9FF5', '#98B2F8', '#A8CEF9']
    : ['#8A9AE8', '#96ACF0', '#A9CEFA'];
  const fillOps = isDark ? [0.22, 0.19, 0.16] : [0.26, 0.23, 0.20];

  const strokeStops = isDark
    ? ['#95A5F2', '#96BEF5', '#9CCAF8']
    : ['#8D9AE2', '#89ACEA', '#86B8EE'];
  const strokeOps = isDark ? [0.60, 0.72, 0.84] : [0.62, 0.72, 0.84];

  return (
    <div
      ref={containerRef}
      style={{
        width: size,
        height: size,
        opacity: isError ? 0.68 : 1,
        transition: 'opacity 280ms ease',
      }}
      className="relative flex items-center justify-center select-none shrink-0"
      aria-label={`凛子 Rinko 标志 · 当前状态：${state}`}
      role="img"
    >
      <svg
        viewBox="0 0 200 200"
        width={size}
        height={size}
        fill="none"
        className="overflow-visible"
      >
        <defs>
          <linearGradient
            id={`rinko-fill-${uid}`}
            gradientUnits="userSpaceOnUse"
            x1="2"
            y1="0"
            x2="84"
            y2="0"
          >
            <stop offset="0%" stopColor={fillStops[0]} stopOpacity={fillOps[0]} />
            <stop offset="48%" stopColor={fillStops[1]} stopOpacity={fillOps[1]} />
            <stop offset="100%" stopColor={fillStops[2]} stopOpacity={fillOps[2]} />
          </linearGradient>

          <linearGradient
            id={`rinko-stroke-${uid}`}
            gradientUnits="userSpaceOnUse"
            x1="2"
            y1="0"
            x2="84"
            y2="0"
          >
            <stop offset="0%" stopColor={strokeStops[0]} stopOpacity={strokeOps[0]} />
            <stop offset="55%" stopColor={strokeStops[1]} stopOpacity={strokeOps[1]} />
            <stop offset="100%" stopColor={strokeStops[2]} stopOpacity={strokeOps[2]} />
          </linearGradient>

          <radialGradient id={`rinko-cushion-${uid}`} cx="50%" cy="50%" r="50%">
            <stop
              offset="0%"
              stopColor={isDark ? '#8EA8F8' : '#B5C6FA'}
              stopOpacity={isDark ? 0.34 : 0.42}
            />
            <stop
              offset="55%"
              stopColor={isDark ? '#98B2F8' : '#C6D4FC'}
              stopOpacity={isDark ? 0.14 : 0.18}
            />
            <stop offset="100%" stopColor="#C6D4FC" stopOpacity="0" />
          </radialGradient>

          <radialGradient id={`rinko-core-${uid}`} cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#FFFFFF" stopOpacity={isDark ? 0.96 : 1.0} />
            <stop offset="24%" stopColor="#FFFFFF" stopOpacity={isDark ? 0.82 : 0.92} />
            <stop
              offset="50%"
              stopColor={isDark ? '#DCEBFF' : '#EDF6FF'}
              stopOpacity={isDark ? 0.42 : 0.56}
            />
            <stop offset="76%" stopColor="#D8E8FF" stopOpacity={isDark ? 0.14 : 0.18} />
            <stop offset="100%" stopColor="#D8E8FF" stopOpacity="0" />
          </radialGradient>
        </defs>

        {/* Soft lavender-blue inner cushion behind curves */}
        <circle cx="100" cy="100" r="28" fill={`url(#rinko-cushion-${uid})`} />

        {/* 6 overlapping continuous closed parametric curves */}
        <g ref={rootGroupRef} transform="translate(100 100)">
          {[0, 1, 2, 3, 4, 5].map((k) => (
            <g
              key={k}
              ref={(el) => {
                lobeGroupRefs.current[k] = el;
              }}
              transform={`rotate(${BASE_PHI0_DEG + k * 60})`}
            >
              <path
                ref={(el) => {
                  lobePathRefs.current[k] = el;
                }}
                d={CANONICAL_PATH}
                fill={`url(#rinko-fill-${uid})`}
                stroke={`url(#rinko-stroke-${uid})`}
                strokeWidth={strokeWidth}
                strokeLinejoin="round"
              />
              {!compact && (
                <path
                  ref={(el) => {
                    lobeArcRefs.current[k] = el;
                  }}
                  d={CANONICAL_ARC}
                  fill="none"
                  stroke="#8EB6EA"
                  strokeOpacity={isDark ? 0.34 : 0.38}
                  strokeWidth="0.78"
                  strokeLinecap="round"
                />
              )}
            </g>
          ))}
        </g>

        {/* Soft white center micro-glow dissolving inner curve tips */}
        <circle
          ref={coreGlowRef}
          cx="0"
          cy="0"
          r="21"
          transform="translate(100 100)"
          fill={`url(#rinko-core-${uid})`}
        />
      </svg>
    </div>
  );
};
