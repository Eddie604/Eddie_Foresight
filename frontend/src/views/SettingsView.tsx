import React, { useState } from 'react';
import { Monitor, Moon, Palette, Sparkles, Sun, Trash2 } from 'lucide-react';
import { RinkoEmblem } from '../components/emblem/RinkoEmblem';
import {
  THEME_OPTIONS,
  useTheme,
  type EmblemQuality,
  type ReducedMotionPref,
  type ScheduleMode,
} from '../context/ThemeContext';
import { useWorkspace } from '../context/WorkspaceContext';
import type { EmblemState, ModelId, TaskId } from '../types/rinko';

export const SettingsView: React.FC = () => {
  const {
    prefs,
    effectiveTheme,
    effectiveMode,
    effectiveReducedMotion,
    updatePrefs,
    setPreview,
    setThemeAndMode,
    resetPrefs,
  } = useTheme();
  const { clearHistory, historyRuns } = useWorkspace();
  const [previewState, setPreviewState] = useState<EmblemState>('idle');

  return (
    <div className="mx-auto max-w-[980px] px-4 sm:px-8 py-7 space-y-7">
      <header className="space-y-1">
        <h1 className="text-[24px] tracking-tight text-[var(--text-primary)]" style={{ fontWeight: 500 }}>
          设置与视觉偏好
        </h1>
        <p className="text-[14px] text-[var(--text-secondary)]">
          管理三套主题、六种日夜视觉模式、Rinko 立体标志渲染质量与本地研究空间偏好。所有设置仅保存在本机浏览器中。
        </p>
      </header>

      {/* Theme & 6 Visual Modes */}
      <section
        className="rounded-[var(--radius-lg)] p-5 space-y-5"
        style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)' }}
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Palette size={17} className="text-[var(--accent)]" />
            <h2 className="text-[16px] font-medium text-[var(--text-primary)]">
              主题与日夜视觉模式
            </h2>
          </div>

          {/* Schedule Mode Selector */}
          <div className="flex flex-wrap items-center gap-1.5 text-[12.5px]">
            {(
              [
                ['manual', '手动切换', <Sun size={13} key="m" />],
                ['system', '跟随系统', <Monitor size={13} key="s" />],
                ['scheduled', '定时切换', <Moon size={13} key="c" />],
              ] as Array<[ScheduleMode, string, React.ReactNode]>
            ).map(([id, label, icon]) => (
              <button
                key={id}
                type="button"
                onClick={() => updatePrefs({ scheduleMode: id })}
                className="inline-flex items-center gap-1.5 rounded-[var(--radius-sm)] px-2.5 py-1.5 transition-colors"
                style={{
                  backgroundColor: prefs.scheduleMode === id ? 'var(--bg-active)' : 'transparent',
                  color: prefs.scheduleMode === id ? 'var(--accent)' : 'var(--text-secondary)',
                  border: '1px solid var(--border-subtle)',
                }}
              >
                {icon}
                <span>{label}</span>
              </button>
            ))}
          </div>
        </div>

        {prefs.scheduleMode === 'scheduled' && (
          <div
            className="flex flex-wrap items-center gap-4 rounded-[var(--radius-sm)] px-3.5 py-2.5 text-[12.5px]"
            style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)' }}
          >
            <span className="text-[var(--text-secondary)]">按本机时钟自动切换日/夜（无需地理位置权限）：</span>
            <label className="flex items-center gap-1.5">
              <span>日间开始</span>
              <select
                value={prefs.dayStartHour}
                onChange={(e) => updatePrefs({ dayStartHour: Number(e.target.value) })}
                className="rounded px-2 py-1 font-mono"
                style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)' }}
              >
                {Array.from({ length: 24 }, (_, h) => (
                  <option key={h} value={h}>
                    {String(h).padStart(2, '0')}:00
                  </option>
                ))}
              </select>
            </label>
            <label className="flex items-center gap-1.5">
              <span>夜间开始</span>
              <select
                value={prefs.dayEndHour}
                onChange={(e) => updatePrefs({ dayEndHour: Number(e.target.value) })}
                className="rounded px-2 py-1 font-mono"
                style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)' }}
              >
                {Array.from({ length: 24 }, (_, h) => (
                  <option key={h} value={h}>
                    {String(h).padStart(2, '0')}:00
                  </option>
                ))}
              </select>
            </label>
          </div>
        )}

        {/* 3 Themes x 2 Modes Cards */}
        <div className="grid gap-4 md:grid-cols-3">
          {THEME_OPTIONS.map((t) => {
            const isSelectedTheme = effectiveTheme === t.id;
            return (
              <div
                key={t.id}
                className="flex flex-col justify-between rounded-[var(--radius-md)] p-4 space-y-3"
                style={{
                  backgroundColor: 'var(--bg-canvas)',
                  border: `1.5px solid ${isSelectedTheme ? 'var(--accent)' : 'var(--border-subtle)'}`,
                }}
              >
                <div className="space-y-1">
                  <div className="flex items-baseline justify-between">
                    <span className="text-[15px] font-medium text-[var(--text-primary)]">{t.name}</span>
                    <span className="text-[11.5px] text-[var(--text-muted)]">{t.enName}</span>
                  </div>
                  <div className="text-[11.5px] text-[var(--accent)]">{t.keywords}</div>
                  <p className="text-[12.5px] leading-relaxed text-[var(--text-secondary)]">
                    {t.description}
                  </p>
                </div>

                {/* Day & Night Swatch Buttons with Live Hover Preview */}
                <div className="grid grid-cols-2 gap-2 pt-1">
                  {(['light', 'dark'] as const).map((m) => {
                    const p = m === 'light' ? t.dayPreview : t.nightPreview;
                    const label = m === 'light' ? t.dayName : t.nightName;
                    const active = effectiveTheme === t.id && effectiveMode === m;
                    return (
                      <button
                        key={m}
                        type="button"
                        onMouseEnter={() => setPreview({ theme: t.id, mode: m })}
                        onMouseLeave={() => setPreview(null)}
                        onClick={() => {
                          setPreview(null);
                          setThemeAndMode(t.id, m);
                        }}
                        className="rounded-[var(--radius-sm)] p-2 text-left transition-all"
                        style={{
                          backgroundColor: p.bg,
                          color: p.text,
                          border: active ? `2px solid ${p.accent}` : `1px solid ${p.secondary}44`,
                        }}
                      >
                        <div className="flex items-center justify-between">
                          <span className="text-[11.5px] font-medium">{label}</span>
                          <span
                            className="h-2.5 w-2.5 rounded-full"
                            style={{ backgroundColor: p.accent }}
                          />
                        </div>
                        <div className="mt-1.5 flex gap-1">
                          <span className="h-1.5 flex-1 rounded-full" style={{ backgroundColor: p.sidebar }} />
                          <span className="h-1.5 flex-1 rounded-full" style={{ backgroundColor: p.accent }} />
                          <span className="h-1.5 flex-1 rounded-full" style={{ backgroundColor: p.secondary }} />
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Emblem & Accessibility */}
      <section
        className="rounded-[var(--radius-lg)] p-5 space-y-4"
        style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)' }}
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Sparkles size={17} className="text-[var(--accent)]" />
            <h2 className="text-[16px] font-medium text-[var(--text-primary)]">
              Rinko 参数化标志与无障碍设置
            </h2>
          </div>
        </div>

        <div className="grid gap-4 sm:grid-cols-2 text-[13px]">
          <label className="space-y-1.5">
            <span className="text-[var(--text-secondary)]">标志动效模式</span>
            <select
              value={prefs.emblemQuality}
              onChange={(e) => updatePrefs({ emblemQuality: e.target.value as EmblemQuality })}
              className="w-full rounded-[var(--radius-sm)] px-3 py-2 outline-none"
              style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)' }}
            >
              <option value="high">标准连续动效（默认）</option>
              <option value="low">轻量低频呼吸模式</option>
              <option value="svg">静态矢量几何图形</option>
              <option value="off">完全关闭标志动画</option>
            </select>
          </label>

          <label className="space-y-1.5">
            <span className="text-[var(--text-secondary)]">减少动态效果</span>
            <select
              value={prefs.reducedMotion}
              onChange={(e) => updatePrefs({ reducedMotion: e.target.value as ReducedMotionPref })}
              className="w-full rounded-[var(--radius-sm)] px-3 py-2 outline-none"
              style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)' }}
            >
              <option value="system">跟随系统设置 (prefers-reduced-motion)</option>
              <option value="on">始终减少动画</option>
              <option value="off">正常动效</option>
            </select>
          </label>
        </div>

        {/* 5-State Interactive Parametric Emblem Preview */}
        <div
          className="flex flex-wrap items-center justify-between gap-4 pt-3"
          style={{ borderTop: '1px solid var(--border-subtle)' }}
        >
          <div className="flex items-center gap-4">
            <RinkoEmblem
              theme={effectiveTheme}
              mode={effectiveMode}
              state={previewState}
              quality={prefs.emblemQuality}
              reducedMotion={effectiveReducedMotion}
              size={72}
            />
            <div className="space-y-0.5">
              <div className="text-[13px] font-medium text-[var(--text-primary)]">
                状态动效预览
              </div>
              <div className="text-[12px] text-[var(--text-muted)]">
                六重旋转对称参数化闭合曲线 · 优雅克制响应真实状态
              </div>
            </div>
          </div>

          <div className="flex flex-wrap gap-1.5 text-[12px]">
            {(
              [
                ['idle', '待机'],
                ['thinking', '思考'],
                ['computing', '计算'],
                ['learning', '学习'],
                ['completed', '完成'],
              ] as Array<[EmblemState, string]>
            ).map(([st, label]) => (
              <button
                key={st}
                type="button"
                onClick={() => setPreviewState(st)}
                className="rounded-full px-3 py-1 transition-colors"
                style={{
                  backgroundColor: previewState === st ? 'var(--bg-active)' : 'transparent',
                  color: previewState === st ? 'var(--accent)' : 'var(--text-secondary)',
                  border: '1px solid var(--border-subtle)',
                }}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      </section>

      {/* Researcher Profile & Defaults */}
      <section
        className="rounded-[var(--radius-lg)] p-5 space-y-4"
        style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)' }}
      >
        <h2 className="text-[16px] font-medium text-[var(--text-primary)]">
          研究者信息与默认配置
        </h2>

        <div className="grid gap-4 sm:grid-cols-3 text-[13px]">
          <label className="space-y-1.5">
            <span className="text-[var(--text-secondary)]">问候称呼</span>
            <input
              type="text"
              value={prefs.userName}
              maxLength={24}
              onChange={(e) => updatePrefs({ userName: e.target.value || '思卿' })}
              className="w-full rounded-[var(--radius-sm)] px-3 py-2 outline-none"
              style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)' }}
            />
          </label>

          <label className="space-y-1.5">
            <span className="text-[var(--text-secondary)]">默认推理引擎</span>
            <select
              value={prefs.defaultModel}
              onChange={(e) => updatePrefs({ defaultModel: e.target.value as ModelId })}
              className="w-full rounded-[var(--radius-sm)] px-3 py-2 outline-none"
              style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)' }}
            >
              <option value="tri">Triad · 在线构造</option>
              <option value="probe">Probe · 分歧实验</option>
              <option value="court">Court · 表示选择</option>
              <option value="kernel">Kernel · 核预测</option>
              <option value="rules">Rules · 规则搜索</option>
              <option value="transplant">Transplant · 冻结迁移</option>
            </select>
          </label>

          <label className="space-y-1.5">
            <span className="text-[var(--text-secondary)]">默认模拟任务</span>
            <select
              value={prefs.defaultTask}
              onChange={(e) => updatePrefs({ defaultTask: e.target.value as TaskId })}
              className="w-full rounded-[var(--radius-sm)] px-3 py-2 outline-none"
              style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)' }}
            >
              <option value="boundary">边界判断</option>
              <option value="switch">条件切换</option>
              <option value="pair">三值组合</option>
            </select>
          </label>
        </div>
      </section>

      {/* Quiet Page Footer: Attribution & Storage Actions */}
      <footer
        className="flex flex-wrap items-center justify-between gap-3 pt-2 pb-4"
      >
        <span className="text-[12.5px] text-[var(--text-muted)]">
          MIT License © 2026 Eddie604 · 本地离线运行，包含开源字体 Inter & JetBrains Mono (OFL-1.1)。
        </span>
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={historyRuns.length === 0}
            onClick={clearHistory}
            className="inline-flex items-center gap-1.5 rounded-[var(--radius-sm)] px-3 py-1.5 text-[12.5px] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]"
            style={{ border: '1px solid var(--border-subtle)' }}
          >
            <Trash2 size={13.5} />
            <span>清空本地历史 ({historyRuns.length})</span>
          </button>
          <button
            type="button"
            onClick={resetPrefs}
            className="rounded-[var(--radius-sm)] px-3 py-1.5 text-[12.5px] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]"
            style={{ border: '1px solid var(--border-subtle)' }}
          >
            恢复默认主题
          </button>
        </div>
      </footer>
    </div>
  );
};
