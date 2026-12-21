import React, { createContext, useContext, useEffect, useMemo, useState } from 'react';
import type {
  ColorMode,
  EmblemQuality,
  Preferences,
  ReducedMotionPref,
  ScheduleMode,
  ThemeId,
} from '../types/rinko';

const STORAGE_KEY = 'rinko.preferences.v1';

export const DEFAULT_PREFERENCES: Preferences = {
  theme: 'polar',
  mode: 'light',
  scheduleMode: 'manual',
  dayStartHour: 7,
  dayEndHour: 19,
  emblemQuality: 'high',
  reducedMotion: 'system',
  userName: '思卿',
  defaultModel: 'tri',
  defaultTask: 'boundary',
  sidebarCollapsed: false,
};

export interface ThemeOption {
  id: ThemeId;
  name: string;
  enName: string;
  dayName: string;
  nightName: string;
  keywords: string;
  description: string;
  dayPreview: { bg: string; sidebar: string; surface: string; accent: string; secondary: string; text: string };
  nightPreview: { bg: string; sidebar: string; surface: string; accent: string; secondary: string; text: string };
}

export const THEME_OPTIONS: ThemeOption[] = [
  {
    id: 'polar',
    name: '极地初雪',
    enName: 'Polar Snow',
    dayName: '晨雪 · 日间',
    nightName: '星霜 · 夜间',
    keywords: '纯净 · 清冷 · 冰川 · 秩序',
    description: '默认主视觉。高通透冰川微光与冷静秩序感，适合长时间专注研究。',
    dayPreview: { bg: '#F7F9FC', sidebar: '#EEF2F8', surface: '#FFFFFF', accent: '#647DE8', secondary: '#ADA0E8', text: '#202738' },
    nightPreview: { bg: '#10131B', sidebar: '#151925', surface: '#1C2130', accent: '#91ACFF', secondary: '#B4A1FA', text: '#E6EBF5' },
  },
  {
    id: 'aurora',
    name: '深空极光',
    enName: 'Cosmic Aurora',
    dayName: '晴空 · 日间',
    nightName: '极夜 · 夜间',
    keywords: '宇宙 · 数学 · 探索 · 深邃',
    description: '极简数学轨迹与极光环境光，凛子标志呈现星轨折射与双曲线几何。',
    dayPreview: { bg: '#F2F7FB', sidebar: '#E8F0F7', surface: '#FCFEFF', accent: '#397FAD', secondary: '#8278D3', text: '#1B3044' },
    nightPreview: { bg: '#0C1120', sidebar: '#11192A', surface: '#192339', accent: '#83CCED', secondary: '#AC9BF5', text: '#E4EFF9' },
  },
  {
    id: 'lunar',
    name: '月下凛花',
    enName: 'Lunar Blossom',
    dayName: '春晓 · 日间',
    nightName: '月影 · 夜间',
    keywords: '月光 · 雾紫 · 淡樱 · 陪伴',
    description: '温和日系纸感与雾紫月影，舒缓行距与花瓣曲面，保持成熟克制。',
    dayPreview: { bg: '#FAF8FB', sidebar: '#F2EDF5', surface: '#FFFDFF', accent: '#9276AF', secondary: '#D6A4B7', text: '#352D40' },
    nightPreview: { bg: '#171520', sidebar: '#211D2B', surface: '#2B2536', accent: '#C6A8E4', secondary: '#E1AEC5', text: '#F0E8F4' },
  },
];

interface ThemeContextValue {
  prefs: Preferences;
  effectiveTheme: ThemeId;
  effectiveMode: ColorMode;
  effectiveReducedMotion: boolean;
  updatePrefs: (patch: Partial<Preferences>) => void;
  setPreview: (preview: { theme: ThemeId; mode: ColorMode } | null) => void;
  setThemeAndMode: (theme: ThemeId, mode: ColorMode) => void;
  toggleDayNight: () => void;
  resetPrefs: () => void;
}

const ThemeContext = createContext<ThemeContextValue | null>(null);

function loadPrefs(): Preferences {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return DEFAULT_PREFERENCES;
    const parsed = JSON.parse(raw) as Partial<Preferences>;
    return { ...DEFAULT_PREFERENCES, ...parsed };
  } catch {
    return DEFAULT_PREFERENCES;
  }
}

export const ThemeProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [prefs, setPrefs] = useState<Preferences>(loadPrefs);
  const [preview, setPreview] = useState<{ theme: ThemeId; mode: ColorMode } | null>(null);
  const [systemDark, setSystemDark] = useState<boolean>(() =>
    typeof window !== 'undefined' && window.matchMedia
      ? window.matchMedia('(prefers-color-scheme: dark)').matches
      : false
  );
  const [systemReducedMotion, setSystemReducedMotion] = useState<boolean>(() =>
    typeof window !== 'undefined' && window.matchMedia
      ? window.matchMedia('(prefers-reduced-motion: reduce)').matches
      : false
  );
  const [clockHour, setClockHour] = useState<number>(() => new Date().getHours());

  useEffect(() => {
    if (!window.matchMedia) return;
    const mqDark = window.matchMedia('(prefers-color-scheme: dark)');
    const mqMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
    const onDark = (e: MediaQueryListEvent) => setSystemDark(e.matches);
    const onMotion = (e: MediaQueryListEvent) => setSystemReducedMotion(e.matches);
    mqDark.addEventListener('change', onDark);
    mqMotion.addEventListener('change', onMotion);
    return () => {
      mqDark.removeEventListener('change', onDark);
      mqMotion.removeEventListener('change', onMotion);
    };
  }, []);

  useEffect(() => {
    if (prefs.scheduleMode !== 'scheduled') return;
    const id = window.setInterval(() => setClockHour(new Date().getHours()), 60_000);
    return () => window.clearInterval(id);
  }, [prefs.scheduleMode]);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(prefs));
    } catch {
      // Ignore storage quota errors in restricted environments
    }
  }, [prefs]);

  const computedMode: ColorMode = useMemo(() => {
    if (prefs.scheduleMode === 'system') return systemDark ? 'dark' : 'light';
    if (prefs.scheduleMode === 'scheduled') {
      const start = prefs.dayStartHour;
      const end = prefs.dayEndHour;
      if (start < end) return clockHour >= start && clockHour < end ? 'light' : 'dark';
      return clockHour >= start || clockHour < end ? 'light' : 'dark';
    }
    return prefs.mode;
  }, [prefs.scheduleMode, prefs.mode, prefs.dayStartHour, prefs.dayEndHour, systemDark, clockHour]);

  const effectiveTheme: ThemeId = preview ? preview.theme : prefs.theme;
  const effectiveMode: ColorMode = preview ? preview.mode : computedMode;

  const effectiveReducedMotion = useMemo(() => {
    if (prefs.reducedMotion === 'on') return true;
    if (prefs.reducedMotion === 'off') return false;
    return systemReducedMotion;
  }, [prefs.reducedMotion, systemReducedMotion]);

  useEffect(() => {
    const root = document.documentElement;
    root.dataset.theme = effectiveTheme;
    root.dataset.mode = effectiveMode;
    root.dataset.reducedMotion = effectiveReducedMotion ? 'true' : 'false';
  }, [effectiveTheme, effectiveMode, effectiveReducedMotion]);

  const updatePrefs = (patch: Partial<Preferences>) => {
    setPrefs((prev) => ({ ...prev, ...patch }));
  };

  const setThemeAndMode = (theme: ThemeId, mode: ColorMode) => {
    setPrefs((prev) => ({ ...prev, theme, mode, scheduleMode: 'manual' }));
  };

  const toggleDayNight = () => {
    const next: ColorMode = effectiveMode === 'light' ? 'dark' : 'light';
    setPrefs((prev) => ({ ...prev, mode: next, scheduleMode: 'manual' }));
  };

  const resetPrefs = () => {
    setPrefs(DEFAULT_PREFERENCES);
  };

  return (
    <ThemeContext.Provider
      value={{
        prefs,
        effectiveTheme,
        effectiveMode,
        effectiveReducedMotion,
        updatePrefs,
        setPreview,
        setThemeAndMode,
        toggleDayNight,
        resetPrefs,
      }}
    >
      {children}
    </ThemeContext.Provider>
  );
};

export function useTheme(): ThemeContextValue {
  const ctx = useContext(ThemeContext);
  if (!ctx) throw new Error('useTheme must be used inside ThemeProvider');
  return ctx;
}

export type { ScheduleMode, EmblemQuality, ReducedMotionPref };
