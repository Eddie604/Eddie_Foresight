import { ResearchThread } from '../components/home/ResearchThread';
import React, { useEffect, useState } from 'react';
import { Activity, BrainCircuit, ExternalLink, Play } from 'lucide-react';
import { RinkoEmblem } from '../components/emblem/RinkoEmblem';
import { TaskComposer } from '../components/home/TaskComposer';
import { useTheme } from '../context/ThemeContext';
import { useWorkspace } from '../context/WorkspaceContext';

function getTimeGreeting(name: string): { greeting: string; sub: string } {
  const h = new Date().getHours();
  if (h >= 5 && h < 11) {
    return { greeting: `早安，${name}。`, sub: '今天，我们一起探索什么？' };
  }
  if (h >= 11 && h < 14) {
    return { greeting: `午安，${name}。`, sub: '准备继续哪一组规则与观测实验？' };
  }
  if (h >= 14 && h < 18) {
    return { greeting: `下午好，${name}。`, sub: '今天，我们一起探索什么？' };
  }
  if (h >= 18 && h < 23) {
    return { greeting: `晚上好，${name}。`, sub: '在安静的本地空间里复核今天的发现。' };
  }
  return { greeting: `夜深了，${name}。`, sub: '凛子仍在待命，随时可以开始轻量观测。' };
}

export const HomeView: React.FC = () => {
  const { prefs, effectiveTheme, effectiveMode, effectiveReducedMotion } = useTheme();
  const { research, emblemState, runExperiment, setPage, sessionRuns, busy } = useWorkspace();
  const [emblemSize, setEmblemSize] = useState(() =>
    typeof window !== 'undefined' && window.innerWidth < 640 ? 136 : 172
  );

  useEffect(() => {
    const onResize = () => {
      setEmblemSize(window.innerWidth < 640 ? 136 : 172);
    };
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, []);

  const { greeting, sub } = getTimeGreeting(prefs.userName || '思卿');

  const quickActions = [
    {
      label: '开始实验',
      icon: <Play size={14} strokeWidth={1.75} />,
      onClick: () => runExperiment({ navigateToLab: true }),
    },
    {
      label: '探索规律',
      icon: <BrainCircuit size={14} strokeWidth={1.75} />,
      onClick: () => setPage('memory'),
    },
    {
      label: '查看学习',
      icon: <Activity size={14} strokeWidth={1.75} />,
      onClick: () => setPage('growth'),
    },
    {
      label: '实验复核',
      icon: <ExternalLink size={14} strokeWidth={1.75} />,
      onClick: () => window.open('/review', '_blank', 'noopener,noreferrer'),
    },
  ];

  if (research.turns.length) {
    return (
      <div className="flex h-[calc(100dvh-3rem)] min-h-[390px] flex-col items-center px-3 pb-4 sm:px-6 sm:pb-6">
        <ResearchThread />
        <TaskComposer />
      </div>
    );
  }

  return (
    <div className="flex min-h-[calc(100vh-3.5rem)] flex-col items-center justify-center px-4 pb-12 pt-4">
      {/* Layer 1: Dynamic Original Rinko Crystal Emblem */}
      <div className="mb-5 sm:mb-6 flex items-center justify-center">
        <RinkoEmblem
          theme={effectiveTheme}
          mode={effectiveMode}
          state={emblemState}
          quality={prefs.emblemQuality}
          reducedMotion={effectiveReducedMotion}
          size={emblemSize}
        />
      </div>

      {/* Layer 2: Natural Time-Aware Greeting */}
      <div className="mb-7 sm:mb-8 text-center">
        <h1
          className="text-[28px] sm:text-[34px] tracking-[-0.02em] text-[var(--text-primary)]"
          style={{ fontWeight: 500, lineHeight: 1.28 }}
        >
          {greeting}
        </h1>
        <p className="mt-2 text-[15px] sm:text-[16px] text-[var(--text-secondary)]">
          {sub}
        </p>
      </div>

      {/* Layer 3: Refined Task Launcher Composer */}
      <TaskComposer />

      {/* Layer 4: Four Lightweight Action Pills (2x2 balanced grid on mobile) */}
      <div className="mt-2 grid grid-cols-2 sm:flex sm:flex-wrap items-center justify-center gap-2.5 w-full max-w-[340px] sm:max-w-none">
        {quickActions.map((act) => (
          <button
            key={act.label}
            type="button"
            disabled={busy && act.label === '开始实验'}
            onClick={act.onClick}
            className="inline-flex items-center justify-center gap-2 rounded-full px-3.5 py-1.5 text-[13px] text-[var(--text-secondary)] transition-colors hover:bg-[var(--bg-surface)] hover:text-[var(--text-primary)]"
            style={{
              border: '1px solid var(--border-subtle)',
            }}
          >
            <span className="text-[var(--accent)]">{act.icon}</span>
            <span>{act.label}</span>
          </button>
        ))}
      </div>

      {/* Subtle Session Continuity Note */}
      {sessionRuns.length > 0 && (
        <div className="mt-6 text-[12px] text-[var(--text-muted)]">
          当前会话已完成 {sessionRuns.length} 轮实验 ·{' '}
          <button
            type="button"
            onClick={() => setPage('lab')}
            className="underline decoration-[var(--border-strong)] underline-offset-4 hover:text-[var(--text-primary)]"
          >
            返回实验室查看详情
          </button>
        </div>
      )}
    </div>
  );
};
