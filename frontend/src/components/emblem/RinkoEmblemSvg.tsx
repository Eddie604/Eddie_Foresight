import React from 'react';
import type { ColorMode, EmblemState, ThemeId } from '../../types/rinko';

interface Props {
  theme: ThemeId;
  mode: ColorMode;
  state: EmblemState;
  size?: number;
  reducedMotion?: boolean;
}

/**
 * Deterministic SVG fallback for Rinko's 6-ribbon interwoven crystal emblem.
 * Used when WebGL is unavailable, disabled, or when user selects SVG quality.
 */
export const RinkoEmblemSvg: React.FC<Props> = ({
  theme,
  mode,
  state,
  size = 168,
  reducedMotion = false,
}) => {
  const palette =
    theme === 'aurora'
      ? mode === 'dark'
        ? { c1: '#A8E0F8', c2: '#83CCED', c3: '#AC9BF5', edge: '#E6F5FF' }
        : { c1: '#68ADD4', c2: '#397FAD', c3: '#8278D3', edge: '#FFFFFF' }
      : theme === 'lunar'
        ? mode === 'dark'
          ? { c1: '#DEC9F2', c2: '#C6A8E4', c3: '#E1AEC5', edge: '#F7EFFB' }
          : { c1: '#B59ECF', c2: '#9276AF', c3: '#D6A4B7', edge: '#FFFFFF' }
        : mode === 'dark'
          ? { c1: '#C6D8FF', c2: '#91ACFF', c3: '#B4A1FA', edge: '#EFF5FF' }
          : { c1: '#A5BAFF', c2: '#647DE8', c3: '#ADA0E8', edge: '#FFFFFF' };

  const isError = state === 'error';
  const isComputing = state === 'computing' || state === 'generating';
  const isObserving = state === 'observing';
  const isInput = state === 'input';

  const coreScale = isInput ? 0.85 : isVerifiedOrGen(state) ? 1.18 : 1;
  const opacity = isError ? 0.58 : 1;

  function isVerifiedOrGen(s: EmblemState) {
    return s === 'verified' || s === 'generating';
  }

  return (
    <div
      className="relative flex items-center justify-center select-none"
      style={{
        width: size,
        height: size,
        opacity,
        transition: reducedMotion ? 'none' : 'opacity 320ms ease, transform 420ms ease',
        transform: isObserving ? 'scale(1.04)' : isInput ? 'scale(0.98)' : 'scale(1)',
      }}
      aria-label={`凛子 Rinko 状态标志：${state}`}
      role="img"
    >
      <svg
        viewBox="0 0 200 200"
        width={size}
        height={size}
        fill="none"
        style={{
          animation:
            reducedMotion || state === 'waiting' || state === 'error'
              ? 'none'
              : isComputing
                ? 'rinko-spin-slow 12s linear infinite'
                : 'rinko-breathe 7.5s ease-in-out infinite',
        }}
      >
        <defs>
          <radialGradient id="rinko-svg-core" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#FFFFFF" stopOpacity="0.98" />
            <stop
              offset="36%"
              stopColor={isError ? '#E09F5A' : palette.c1}
              stopOpacity="0.72"
            />
            <stop
              offset="75%"
              stopColor={isError ? '#C97A36' : palette.c2}
              stopOpacity="0.18"
            />
            <stop offset="100%" stopColor={palette.c2} stopOpacity="0" />
          </radialGradient>
          <linearGradient id="rinko-svg-blade-a" x1="15%" y1="10%" x2="85%" y2="90%">
            <stop offset="0%" stopColor={palette.c1} stopOpacity="0.54" />
            <stop offset="50%" stopColor={palette.c2} stopOpacity="0.28" />
            <stop offset="100%" stopColor={palette.c3} stopOpacity="0.48" />
          </linearGradient>
          <linearGradient id="rinko-svg-blade-b" x1="85%" y1="15%" x2="15%" y2="85%">
            <stop offset="0%" stopColor={palette.c3} stopOpacity="0.5" />
            <stop offset="50%" stopColor={palette.c1} stopOpacity="0.3" />
            <stop offset="100%" stopColor={palette.c2} stopOpacity="0.48" />
          </linearGradient>
        </defs>

        <circle cx="100" cy="100" r={44 * coreScale} fill="url(#rinko-svg-core)" />

        {theme === 'aurora' && (
          <ellipse
            cx="100"
            cy="100"
            rx="78"
            ry="30"
            transform="rotate(-24 100 100)"
            stroke={palette.c2}
            strokeOpacity="0.35"
            strokeWidth="0.9"
            strokeDasharray="3 5"
          />
        )}

        {[0, 1, 2, 3, 4, 5].map((k) => {
          const rot = k * 60 + (k % 2 === 0 ? -8 : 8);
          const spread = isObserving ? 5 : 0;
          return (
            <g
              key={k}
              transform={`rotate(${rot} 100 100) translate(0 ${-spread})`}
              opacity={0.78 + (k % 3) * 0.08}
            >
              <path
                d="M 100 84 C 118 72, 134 38, 114 22 C 98 10, 82 28, 86 58 C 89 76, 95 82, 100 84 Z"
                fill={`url(#rinko-svg-blade-${k % 2 === 0 ? 'a' : 'b'})`}
                stroke={palette.edge}
                strokeOpacity={mode === 'dark' ? 0.72 : 0.88}
                strokeWidth="1.25"
              />
              <path
                d="M 100 80 C 110 66, 118 40, 106 27"
                stroke={palette.edge}
                strokeOpacity="0.45"
                strokeWidth="0.8"
                strokeLinecap="round"
              />
            </g>
          );
        })}

        <circle cx="100" cy="100" r={12 * coreScale} fill="url(#rinko-svg-core)" />
        <circle cx="100" cy="100" r={4.2 * coreScale} fill="#FFFFFF" fillOpacity="0.95" />
      </svg>
    </div>
  );
};
