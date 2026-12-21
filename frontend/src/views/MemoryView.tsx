import React, { useState } from 'react';
import { BrainCircuit, Play, Star } from 'lucide-react';
import { useWorkspace } from '../context/WorkspaceContext';

export const MemoryView: React.FC = () => {
  const {
    meta,
    activeRun,
    runExperiment,
    busy,
    toggleStar,
    isStarred,
  } = useWorkspace();
  const [selectedPath, setSelectedPath] = useState(0);
  const [selectedGen, setSelectedGen] = useState(16);
  const [withPrior, setWithPrior] = useState(false);

  const snapshots = meta?.snapshots ?? [];
  const snap = snapshots[selectedPath];
  const termsAtGen = snap?.M?.[selectedGen] ?? [];

  const starId = `snap-p${selectedPath}-g${selectedGen}`;

  return (
    <div className="mx-auto max-w-[1040px] px-4 sm:px-8 py-7 space-y-6">
      <header className="space-y-1">
        <div className="flex items-center gap-2">
          <BrainCircuit size={18} className="text-[var(--accent)]" />
          <h1 className="text-[24px] tracking-tight text-[var(--text-primary)]" style={{ fontWeight: 500 }}>
            知识与记忆
          </h1>
        </div>
        <p className="text-[14px] text-[var(--text-secondary)]">
          查看当前会话内的瞬时表示记忆，以及随项目分发的冻结源训练快照库（Path 0–2, Generation 0–16）。
        </p>
      </header>

      {/* Quiet Editorial Boundary Footnote */}
      <p
        className="pl-3 text-[13px] text-[var(--text-secondary)]"
        style={{ borderLeft: '2px solid var(--accent)' }}
      >
        通用外部文档知识库与向量检索尚未接入。此处展示的记忆完全来自当前进程内 Rinko 求解器状态与{' '}
        <code className="font-mono">rinko/snapshots.py</code> 中的真实源训练轨迹。
      </p>

      {/* Section 1: Active Session Memory (Hairline-separated, no inner boxes) */}
      <section
        className="rounded-[var(--radius-lg)] p-5 space-y-3"
        style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)' }}
      >
        <h2 className="text-[16px] font-medium text-[var(--text-primary)]">
          当前会话表示与证据状态
        </h2>
        {!activeRun ? (
          <p className="text-[13px] text-[var(--text-muted)]">
            当前暂无活跃运行结果。启动一次实验后，此处会显示生成的评分项 (terms) 与证据计数。
          </p>
        ) : (
          <div className="space-y-3 text-[13px]">
            <div className="flex flex-wrap gap-5 font-mono tabular-nums text-[var(--text-secondary)]">
              <span>引擎：{activeRun.model}</span>
              <span>轮次：第 {activeRun.round} 轮</span>
              <span>表示项：{activeRun.terms.length} 项</span>
              <span>证据计数：{activeRun.evidence}</span>
            </div>
            {activeRun.terms.length > 0 && (
              <div
                className="grid gap-x-6 sm:grid-cols-2 lg:grid-cols-3 divide-y sm:divide-y-0"
                style={{ borderTop: '1px solid var(--border-subtle)', borderColor: 'var(--border-subtle)' }}
              >
                {activeRun.terms.map(([u, v, w], idx) => (
                  <div
                    key={idx}
                    className="flex items-center justify-between py-2 font-mono text-[12px] tabular-nums"
                    style={{ borderBottom: '1px solid var(--border-subtle)' }}
                  >
                    <span>
                      #{idx + 7} = f[{u}] · f[{v}]
                    </span>
                    <span className="text-[var(--accent)]">{w.toFixed(4)}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </section>

      {/* Section 2: Frozen Source Training Snapshot Bank (Clean 2-column hairline split) */}
      <section
        className="rounded-[var(--radius-lg)] p-5 space-y-5"
        style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)' }}
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-[16px] font-medium text-[var(--text-primary)]">
              冻结源训练快照库 (snapshots.py)
            </h2>
            <p className="text-[12.5px] text-[var(--text-muted)]">
              选择三条源训练路径与 0–16 代程序快照，并直接加载至实验室使用 Transplant 引擎评估。
            </p>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() =>
                toggleStar({
                  id: starId,
                  kind: 'snapshot',
                  label: `快照 Path ${selectedPath} · Gen ${selectedGen}`,
                  sublabel: `${termsAtGen.length} 评分项`,
                })
              }
              className="inline-flex h-8 items-center gap-1.5 rounded-[var(--radius-sm)] px-2.5 text-[12.5px] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]"
              style={{ border: '1px solid var(--border-subtle)' }}
            >
              <Star
                size={13.5}
                fill={isStarred(starId) ? 'var(--accent)' : 'none'}
                style={{ color: isStarred(starId) ? 'var(--accent)' : 'inherit' }}
              />
              <span>收藏快照</span>
            </button>

            <button
              type="button"
              disabled={busy}
              onClick={() =>
                runExperiment({
                  model: 'transplant',
                  path: selectedPath,
                  generation: selectedGen,
                  prior: withPrior,
                  forceNewSession: true,
                  navigateToLab: true,
                })
              }
              className="inline-flex h-8 items-center gap-1.5 rounded-[var(--radius-sm)] px-3 text-[12.5px] font-medium"
              style={{ backgroundColor: 'var(--accent)', color: 'var(--accent-fg)' }}
            >
              <Play size={13} />
              <span>以 Transplant 运行</span>
            </button>
          </div>
        </div>

        {/* Custom-styled Path, Generation Range & Prior Checkbox */}
        <div
          className="flex flex-wrap items-center gap-5 py-3 text-[13px]"
          style={{
            borderTop: '1px solid var(--border-subtle)',
            borderBottom: '1px solid var(--border-subtle)',
          }}
        >
          <div className="flex items-center gap-1.5">
            <span className="text-[var(--text-secondary)]">源路径：</span>
            {[0, 1, 2].map((p) => (
              <button
                key={p}
                type="button"
                onClick={() => setSelectedPath(p)}
                className="rounded-full px-2.5 py-0.5 font-mono text-[12px]"
                style={{
                  backgroundColor: selectedPath === p ? 'var(--bg-active)' : 'transparent',
                  color: selectedPath === p ? 'var(--accent)' : 'var(--text-secondary)',
                  border: '1px solid var(--border-subtle)',
                }}
              >
                Path {p}
              </button>
            ))}
          </div>

          <label className="flex items-center gap-2.5">
            <span className="font-mono text-[12.5px] tabular-nums text-[var(--text-secondary)]">
              代数 Gen {String(selectedGen).padStart(2, '0')}
            </span>
            <input
              type="range"
              min={0}
              max={16}
              value={selectedGen}
              onChange={(e) => setSelectedGen(Number(e.target.value))}
              className="rinko-range w-32"
            />
          </label>

          <label className="flex items-center gap-2 text-[12.5px] text-[var(--text-secondary)] cursor-pointer">
            <input
              type="checkbox"
              checked={withPrior}
              onChange={(e) => setWithPrior(e.target.checked)}
              className="rinko-checkbox"
            />
            <span>启用源先验 K</span>
          </label>
        </div>

        {snap && (
          <div className="grid gap-6 lg:grid-cols-2 lg:divide-x" style={{ borderColor: 'var(--border-subtle)' }}>
            {/* 8D Prior Vector K */}
            <div className="space-y-2.5 lg:pr-6">
              <div className="text-[12.5px] font-medium text-[var(--text-secondary)]">
                结构评分先验向量 K（8 维）
              </div>
              <div className="space-y-2 font-mono text-[12px] tabular-nums">
                {snap.K.map((val, idx) => {
                  const pct = Math.min(100, Math.round((Math.abs(val) / 1.5) * 100));
                  return (
                    <div key={idx} className="grid grid-cols-[42px_1fr_72px] items-center gap-2.5">
                      <span className="text-[var(--text-muted)]">K[{idx}]</span>
                      <div className="h-1.5 rounded-full overflow-hidden" style={{ backgroundColor: 'var(--bg-subtle)' }}>
                        <div
                          className="h-full rounded-full"
                          style={{
                            width: `${pct}%`,
                            backgroundColor: val >= 0 ? 'var(--viz-ok)' : 'var(--viz-err)',
                          }}
                        />
                      </div>
                      <span className="text-right">{val.toFixed(4)}</span>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* M[generation] executable terms (Clean hairline rows, no boxed list items) */}
            <div className="space-y-2.5 lg:pl-6" style={{ borderColor: 'var(--border-subtle)' }}>
              <div className="text-[12.5px] font-medium text-[var(--text-secondary)]">
                第 {selectedGen} 代评分程序项 M（共 {termsAtGen.length} 项）
              </div>
              {termsAtGen.length === 0 ? (
                <p className="py-6 text-center text-[12.5px] text-[var(--text-muted)]">
                  第 0 代为空初始程序（无附加乘积项）。
                </p>
              ) : (
                <div className="max-h-[248px] overflow-y-auto divide-y font-mono text-[12px] tabular-nums" style={{ borderColor: 'var(--border-subtle)' }}>
                  {termsAtGen.map(([u, v, w], idx) => (
                    <div
                      key={idx}
                      className="flex items-center justify-between py-1.5 pr-1"
                      style={{ borderColor: 'var(--border-subtle)' }}
                    >
                      <span>
                        #{idx + 7} ← term[{u}] × term[{v}]
                        {(u >= 7 || v >= 7) && (
                          <span className="ml-2 text-[10.5px] text-[var(--accent)]">递归引用</span>
                        )}
                      </span>
                      <span style={{ color: w >= 0 ? 'var(--viz-ok)' : 'var(--viz-err)' }}>
                        {w >= 0 ? '+' : ''}
                        {w.toFixed(5)}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}
      </section>
    </div>
  );
};
