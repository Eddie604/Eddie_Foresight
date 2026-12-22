import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  Atom,
  BookOpen,
  BrainCircuit,
  FlaskConical,
  Home,
  Moon,
  PanelLeft,
  Play,
  Search,
  Settings,
  SlidersHorizontal,
  Sun,
} from 'lucide-react';
import { THEME_OPTIONS, useTheme } from '../../context/ThemeContext';
import { useWorkspace } from '../../context/WorkspaceContext';

interface CommandItem {
  id: string;
  group: string;
  label: string;
  hint: string;
  icon: React.ReactNode;
  action: () => void;
}

export const CommandPalette: React.FC = () => {
  const {
    commandOpen,
    setCommandOpen,
    setPage,
    runExperiment,
    historyRuns,
    setActiveRunUid,
    setConfig,
    setInspectorOpen,
  } = useWorkspace();
  const { setThemeAndMode, effectiveMode, toggleDayNight, prefs, updatePrefs } = useTheme();
  const [query, setQuery] = useState('');
  const [selectedIdx, setSelectedIdx] = useState(0);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (commandOpen) {
      setQuery('');
      setSelectedIdx(0);
      window.setTimeout(() => inputRef.current?.focus(), 20);
    }
  }, [commandOpen]);

  const items: CommandItem[] = useMemo(() => {
    const base: CommandItem[] = [
      {
        id: 'run-current',
        group: '快速实验',
        label: '运行当前配置的实验',
        hint: '实验室',
        icon: <Play size={15} />,
        action: () => runExperiment({ navigateToLab: true }),
      },
      {
        id: 'run-3',
        group: '快速实验',
        label: '连续运行 3 轮当前实验',
        hint: '多轮学习',
        icon: <Play size={15} />,
        action: () => runExperiment({ rounds: 3, navigateToLab: true }),
      },
      {
        id: 'nav-home',
        group: '视图导航',
        label: '工作空间首页',
        hint: 'Home',
        icon: <Home size={15} />,
        action: () => setPage('home'),
      },
      {
        id: 'nav-lab',
        group: '视图导航',
        label: '实验室 · 可视化与预测分析',
        hint: 'Lab',
        icon: <FlaskConical size={15} />,
        action: () => setPage('lab'),
      },
      {
        id: 'nav-science',
        group: '视图导航',
        label: '数理创造 · 物理与数学自主发现 (v3)',
        hint: 'Science',
        icon: <Atom size={15} />,
        action: () => setPage('science'),
      },
      {
        id: 'nav-research',
        group: '视图导航',
        label: '自主研究报告与实验复核',
        hint: 'Research',
        icon: <BookOpen size={15} />,
        action: () => setPage('research'),
      },
      {
        id: 'nav-memory',
        group: '视图导航',
        label: '知识与记忆 · 表示与冻结快照',
        hint: 'Memory',
        icon: <BrainCircuit size={15} />,
        action: () => setPage('memory'),
      },
      {
        id: 'nav-growth',
        group: '视图导航',
        label: '成长中心 · 科研记录与能力验证',
        hint: 'Growth',
        icon: <Activity size={15} />,
        action: () => setPage('growth'),
      },
      {
        id: 'nav-settings',
        group: '视图导航',
        label: '设置 · 主题、动画与偏好',
        hint: 'Settings',
        icon: <Settings size={15} />,
        action: () => setPage('settings'),
      },
      {
        id: 'toggle-inspector',
        group: '快捷操作',
        label: '切换右侧技术检查器',
        hint: 'Ctrl I',
        icon: <SlidersHorizontal size={15} />,
        action: () => setInspectorOpen((v) => !v),
      },
      {
        id: 'toggle-sidebar',
        group: '快捷操作',
        label: '折叠或展开左侧导航栏',
        hint: 'Ctrl B',
        icon: <PanelLeft size={15} />,
        action: () => updatePrefs({ sidebarCollapsed: !prefs.sidebarCollapsed }),
      },
      {
        id: 'toggle-mode',
        group: '外观主题',
        label: effectiveMode === 'light' ? '切换到夜间模式' : '切换到日间模式',
        hint: 'Theme',
        icon: effectiveMode === 'light' ? <Moon size={15} /> : <Sun size={15} />,
        action: toggleDayNight,
      },
      ...THEME_OPTIONS.map((t) => ({
        id: `theme-${t.id}`,
        group: '外观主题',
        label: `切换主题：${t.name} (${t.enName})`,
        hint: effectiveMode === 'light' ? t.dayName : t.nightName,
        icon: (
          <span
            className="inline-block h-3 w-3 rounded-full"
            style={{
              backgroundColor:
                effectiveMode === 'light' ? t.dayPreview.accent : t.nightPreview.accent,
            }}
          />
        ),
        action: () => setThemeAndMode(t.id, effectiveMode),
      })),
      ...(['tri', 'probe', 'court', 'kernel', 'rules', 'transplant'] as const).map((m) => ({
        id: `model-${m}`,
        group: '切换计算引擎',
        label: `选择引擎：${m.toUpperCase()}`,
        hint: 'Engine',
        icon: <FlaskConical size={15} />,
        action: () => {
          setConfig({ model: m });
          setPage('lab');
        },
      })),
      ...historyRuns
        .slice(-6)
        .reverse()
        .map((r) => ({
          id: `hist-${r.uid}`,
          group: '最近实验记录',
          label: `${r.model.toUpperCase()} · ${r.task} · 第 ${r.round} 轮 (种子 ${r.seed})`,
          hint: `${(((96 - r.errors) / 96) * 100).toFixed(1)}%`,
          icon: <Activity size={15} />,
          action: () => {
            setActiveRunUid(r.uid);
            setPage('lab');
          },
        })),
    ];

    const q = query.trim().toLowerCase();
    if (!q) return base;
    return base.filter(
      (item) =>
        item.label.toLowerCase().includes(q) ||
        item.group.toLowerCase().includes(q) ||
        item.hint.toLowerCase().includes(q)
    );
  }, [
    query,
    runExperiment,
    setPage,
    setInspectorOpen,
    effectiveMode,
    toggleDayNight,
    setThemeAndMode,
    setConfig,
    historyRuns,
    setActiveRunUid,
  ]);

  useEffect(() => {
    setSelectedIdx(0);
  }, [query]);

  if (!commandOpen) return null;

  const execute = (item: CommandItem) => {
    setCommandOpen(false);
    item.action();
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center pt-[12vh] px-4"
      role="dialog"
      aria-modal="true"
      aria-label="全局搜索与命令面板"
    >
      <div
        className="fixed inset-0 bg-black/35 backdrop-blur-[2px]"
        onClick={() => setCommandOpen(false)}
      />

      <div
        className="relative z-10 w-full max-w-[660px] overflow-hidden rounded-[var(--radius-lg)]"
        style={{
          backgroundColor: 'var(--bg-surface)',
          border: '1px solid var(--border-strong)',
          boxShadow: 'var(--shadow-popover)',
        }}
      >
        {/* Search Input Header */}
        <div
          className="flex h-14 items-center gap-3 px-4"
          style={{ borderBottom: '1px solid var(--border-subtle)' }}
        >
          <Search size={16} className="shrink-0 text-[var(--text-muted)]" />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Escape') {
                setCommandOpen(false);
              } else if (e.key === 'ArrowDown') {
                e.preventDefault();
                setSelectedIdx((i) => Math.min(items.length - 1, i + 1));
              } else if (e.key === 'ArrowUp') {
                e.preventDefault();
                setSelectedIdx((i) => Math.max(0, i - 1));
              } else if (e.key === 'Enter' && items[selectedIdx]) {
                e.preventDefault();
                execute(items[selectedIdx]);
              }
            }}
            placeholder="搜索功能页面、计算引擎、主题模式或最近实验…"
            className="w-full bg-transparent text-[14.5px] text-[var(--text-primary)] placeholder:text-[var(--text-muted)] outline-none"
          />
          <kbd className="kbd-chip shrink-0">ESC</kbd>
        </div>

        {/* Results List */}
        <div className="max-h-[48vh] overflow-y-auto p-2 pb-4" style={{ scrollPaddingBottom: '12px' }}>
          {items.length === 0 ? (
            <div className="py-10 text-center text-[13px] text-[var(--text-muted)]">
              未找到匹配的操作或记录
            </div>
          ) : (
            items.map((item, idx) => {
              const selected = idx === selectedIdx;
              return (
                <button
                  key={item.id}
                  type="button"
                  onMouseEnter={() => setSelectedIdx(idx)}
                  onClick={() => execute(item)}
                  className="flex w-full items-center justify-between rounded-[var(--radius-sm)] px-3 py-2 text-left transition-colors"
                  style={{
                    backgroundColor: selected ? 'var(--bg-active)' : 'transparent',
                    color: selected ? 'var(--text-primary)' : 'var(--text-secondary)',
                  }}
                >
                  <span className="flex items-center gap-2.5 min-w-0">
                    <span style={{ color: selected ? 'var(--accent)' : 'var(--text-muted)' }}>
                      {item.icon}
                    </span>
                    <span className="truncate text-[13.5px]">{item.label}</span>
                  </span>
                  <span className="ml-3 shrink-0 text-[11.5px] text-[var(--text-muted)]">
                    {item.group} · {item.hint}
                  </span>
                </button>
              );
            })
          )}
        </div>

        {/* Footer Hints */}
        <div
          className="flex items-center justify-between px-4 py-2 text-[11.5px] text-[var(--text-muted)]"
          style={{
            backgroundColor: 'var(--bg-subtle)',
            borderTop: '1px solid var(--border-subtle)',
          }}
        >
          <span>↑↓ 选择 · Enter 执行</span>
          <span>Rinko 本地研究工作空间</span>
        </div>
      </div>
    </div>
  );
};
