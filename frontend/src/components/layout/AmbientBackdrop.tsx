import React from 'react';
import { useTheme } from '../../context/ThemeContext';

/**
 * Calm, low-density theme-specific ambient background layer with micro-dithering
 * to prevent 8-bit radial-gradient banding while giving Polar Snow, Cosmic Aurora,
 * and Lunar Blossom distinct atmospheric character.
 */
export const AmbientBackdrop: React.FC = () => {
  const { effectiveTheme, effectiveMode } = useTheme();
  const isDark = effectiveMode === 'dark';

  return (
    <div
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 overflow-hidden"
      style={{ zIndex: 0 }}
    >
      {/* Primary smooth ambient wash */}
      <div
        className="absolute inset-0"
        style={{
          background:
            effectiveTheme === 'polar'
              ? `radial-gradient(66% 52% at 54% 12%, var(--ambient-1) 0%, transparent 74%), radial-gradient(48% 42% at 82% 82%, var(--ambient-2) 0%, transparent 78%)`
              : effectiveTheme === 'aurora'
                ? `radial-gradient(76% 48% at 48% 4%, var(--ambient-1) 0%, transparent 72%), radial-gradient(56% 48% at 20% 82%, var(--ambient-2) 0%, transparent 76%)`
                : `radial-gradient(62% 50% at 74% 12%, var(--ambient-1) 0%, transparent 74%), radial-gradient(50% 44% at 28% 84%, var(--ambient-2) 0%, transparent 78%)`,
        }}
      />

      {/* Polar Snow: subtle glacier crystalline hex-lattice watermark */}
      {effectiveTheme === 'polar' && (
        <svg
          className="absolute inset-0 h-full w-full"
          viewBox="0 0 1440 900"
          preserveAspectRatio="xMidYMid slice"
          style={{ opacity: isDark ? 0.035 : 0.04 }}
        >
          <polygon
            points="720,160 880,252 880,436 720,528 560,436 560,252"
            fill="none"
            stroke="currentColor"
            strokeWidth="0.7"
          />
          <polygon
            points="720,90 950,222 950,486 720,618 490,486 490,222"
            fill="none"
            stroke="currentColor"
            strokeWidth="0.55"
            strokeDasharray="4 8"
          />
        </svg>
      )}

      {/* Cosmic Aurora: astronomical polar coordinate arcs & degree ticks */}
      {effectiveTheme === 'aurora' && (
        <svg
          className="absolute inset-0 h-full w-full"
          viewBox="0 0 1440 900"
          preserveAspectRatio="xMidYMid slice"
          style={{ opacity: isDark ? 0.075 : 0.06 }}
        >
          <circle cx="720" cy="350" r="225" fill="none" stroke="currentColor" strokeWidth="0.8" strokeDasharray="3 7" />
          <circle cx="720" cy="350" r="395" fill="none" stroke="currentColor" strokeWidth="0.7" />
          <ellipse cx="720" cy="350" rx="560" ry="205" transform="rotate(-14 720 350)" fill="none" stroke="currentColor" strokeWidth="0.75" />
          <line x1="280" y1="350" x2="1160" y2="350" stroke="currentColor" strokeWidth="0.5" strokeDasharray="2 10" />
        </svg>
      )}

      {/* Lunar Blossom: soft moonlit botanical curve */}
      {effectiveTheme === 'lunar' && (
        <svg
          className="absolute right-0 top-0 h-[620px] w-[620px]"
          viewBox="0 0 420 420"
          style={{ opacity: isDark ? 0.065 : 0.06 }}
        >
          <path
            d="M 390 36 C 312 94, 258 156, 236 254 C 296 226, 352 162, 390 36 Z"
            fill="none"
            stroke="currentColor"
            strokeWidth="0.95"
          />
          <path
            d="M 360 12 C 276 58, 208 128, 190 218"
            fill="none"
            stroke="currentColor"
            strokeWidth="0.75"
            strokeDasharray="2 6"
          />
          <circle cx="315" cy="95" r="78" fill="none" stroke="currentColor" strokeWidth="0.55" strokeDasharray="3 7" />
        </svg>
      )}

      {/* Ultra-fine SVG noise dither to smooth radial gradient Mach banding */}
      <svg className="absolute inset-0 h-full w-full" style={{ opacity: 0.018 }}>
        <filter id="rinko-dither">
          <feTurbulence type="fractalNoise" baseFrequency="0.8" numOctaves="2" stitchTiles="stitch" />
        </filter>
        <rect width="100%" height="100%" filter="url(#rinko-dither)" />
      </svg>
    </div>
  );
};
