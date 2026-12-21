import React from 'react';
import { ExternalLink, RefreshCw, X } from 'lucide-react';
import { useWorkspace } from '../../context/WorkspaceContext';
import type { ModelId, TaskId } from '../../types/rinko';

export const RightInspector: React.FC = () => {
  const {
    inspectorOpen,
    setInspectorOpen,
    meta,
    config,
    setConfig,
    randomizeSeed,
    sessionId,
    sessionRuns,
    activeRun,
    canContinueSession,
    runExperiment,
    busy,
  } = useWorkspace();

  if (!inspectorOpen) return null;

  const currentModel = meta?.models.find((m) => m.id === config.model);
  const currentTask = meta?.tasks.find((t) => t.id === config.task);
  const run = activeRun;
  const accuracy = run ? (((96 - run.errors) / 96) * 100).toFixed(1) : null;

  return (
    <aside
      aria-label="右侧信息栏"
      className="fixed inset-y-0 right-0 z-40 flex w-[min(92vw,348px)] flex-col overflow-y-auto xl:static xl:z-20 xl:w-[348px] xl:shrink-0"
      style={{
        backgroundColor: 'var(--bg-surface)',
        borderLeft: '1px solid var(--border-subtle)',
        boxShadow: 'var(--shadow-popover)',
      }}
    >
      {/* Header */}
      <div
        className="flex h-14 shrink-0 items-center justify-between px-4"
        style={{ borderBottom: '1px solid var(--border-subtle)' }}
      >
        <div className="text-[14px] font-medium text-[var(--text-primary)]">
          技术检查器与参数
        </div>
        <button
          type="button"
          onClick={() => setInspectorOpen(false)}
          aria-label="关闭右侧信息栏"
          className="flex h-7 w-7 items-center justify-center rounded-md text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
        >
          <X size={15} />
        </button>
      </div>

      <div className="flex-1 space-y-5 p-4 text-[13px]">
        {/* Engine & Task Parameters */}
        <section className="space-y-3">
          <h3 className="text-[12px] font-medium text-[var(--text-muted)]">
            实验配置
          </h3>

          <label className="block space-y-1">
            <span className="text-[12px] text-[var(--text-secondary)]">当前计算引擎</span>
            <select
              value={config.model}
              onChange={(e) => setConfig({ model: e.target.value as ModelId })}
              className="w-full rounded-[var(--radius-sm)] px-2.5 py-2 text-[13px] outline-none"
              style={{
                backgroundColor: 'var(--bg-canvas)',
                border: '1px solid var(--border-subtle)',
              }}
            >
              {(meta?.models ?? [
                { id: 'tri', name: 'Triad · 在线构造' },
                { id: 'probe', name: 'Probe · 分歧实验' },
                { id: 'court', name: 'Court · 表示选择' },
                { id: 'kernel', name: 'Kernel · 核预测' },
                { id: 'rules', name: 'Rules · 规则搜索' },
                { id: 'transplant', name: 'Transplant · 冻结迁移' },
              ]).map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}
                </option>
              ))}
            </select>
          </label>
          {currentModel && (
            <p className="text-[12px] leading-relaxed text-[var(--text-muted)]">
              {currentModel.summary}
            </p>
          )}

          <label className="block space-y-1">
            <span className="text-[12px] text-[var(--text-secondary)]">当前模拟任务</span>
            <select
              value={config.task}
              onChange={(e) => setConfig({ task: e.target.value as TaskId })}
              className="w-full rounded-[var(--radius-sm)] px-2.5 py-2 text-[13px] outline-none"
              style={{
                backgroundColor: 'var(--bg-canvas)',
                border: '1px solid var(--border-subtle)',
              }}
            >
              {(meta?.tasks ?? [
                { id: 'boundary', name: '边界判断' },
                { id: 'switch', name: '条件切换' },
                { id: 'pair', name: '三值组合' },
              ]).map((t) => (
                <option key={t.id} value={t.id}>
                  {t.name}
                </option>
              ))}
            </select>
          </label>
          {currentTask && (
            <div
              className="rounded-[var(--radius-sm)] px-2.5 py-2 font-mono text-[11.5px] text-[var(--text-secondary)]"
              style={{
                backgroundColor: 'var(--bg-canvas)',
                border: '1px solid var(--border-subtle)',
              }}
            >
              {currentTask.formula}
            </div>
          )}

          {config.model === 'transplant' && (
            <div
              className="space-y-2.5 rounded-[var(--radius-sm)] p-3"
              style={{
                backgroundColor: 'var(--bg-canvas)',
                border: '1px solid var(--border-subtle)',
              }}
            >
              <div className="text-[12px] font-medium text-[var(--text-secondary)]">
                冻结快照参数 (Transplant)
              </div>
              <div className="grid grid-cols-2 gap-2">
                <label className="space-y-1">
                  <span className="text-[11.5px] text-[var(--text-muted)]">源路径 (0–2)</span>
                  <select
                    value={config.path}
                    onChange={(e) => setConfig({ path: Number(e.target.value) })}
                    className="w-full rounded-md px-2 py-1.5 font-mono text-[12px]"
                    style={{
                      backgroundColor: 'var(--bg-surface)',
                      border: '1px solid var(--border-subtle)',
                    }}
                  >
                    {[0, 1, 2].map((p) => (
                      <option key={p} value={p}>
                        Path {p}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="space-y-1">
                  <span className="text-[11.5px] text-[var(--text-muted)]">代数 (0–16)</span>
                  <select
                    value={config.generation}
                    onChange={(e) => setConfig({ generation: Number(e.target.value) })}
                    className="w-full rounded-md px-2 py-1.5 font-mono text-[12px]"
                    style={{
                      backgroundColor: 'var(--bg-surface)',
                      border: '1px solid var(--border-subtle)',
                    }}
                  >
                    {Array.from({ length: 17 }, (_, g) => (
                      <option key={g} value={g}>
                        Gen {g}
                      </option>
                    ))}
                  </select>
                </label>
              </div>
              <label className="flex items-center gap-2 text-[12px] text-[var(--text-secondary)] cursor-pointer">
                <input
                  type="checkbox"
                  checked={config.prior}
                  onChange={(e) => setConfig({ prior: e.target.checked })}
                  className="rinko-checkbox"
                />
                <span>附加源先验偏好向量 K</span>
              </label>
            </div>
          )}

          {/* Random Seed */}
          <div className="space-y-1">
            <span className="text-[12px] text-[var(--text-secondary)]">随机种子</span>
            <div
              className="flex items-center rounded-[var(--radius-sm)] px-2.5 py-1.5"
              style={{
                backgroundColor: 'var(--bg-canvas)',
                border: '1px solid var(--border-subtle)',
              }}
            >
              <input
                type="number"
                min={0}
                max={2147483647}
                value={config.seed}
                onChange={(e) => {
                  const val = Number(e.target.value);
                  if (!Number.isNaN(val)) {
                    setConfig({ seed: Math.max(0, Math.min(2147483647, Math.floor(val))) });
                  }
                }}
                className="w-full bg-transparent font-mono text-[13px] tabular-nums outline-none"
              />
              <button
                type="button"
                onClick={randomizeSeed}
                title="随机生成种子"
                className="rounded p-1 text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
              >
                <RefreshCw size={14} />
              </button>
            </div>
          </div>

          <button
            type="button"
            disabled={busy}
            onClick={() => runExperiment({ navigateToLab: true })}
            className="w-full rounded-[var(--radius-sm)] py-2 text-[13px] font-medium transition-opacity"
            style={{
              backgroundColor: 'var(--accent)',
              color: 'var(--accent-fg)',
            }}
          >
            {busy
              ? '正在推理…'
              : canContinueSession
                ? `运行第 ${(sessionRuns.at(-1)?.round ?? 0) + 1} 轮`
                : '开始新实验'}
          </button>
        </section>

        <div className="h-px w-full" style={{ backgroundColor: 'var(--border-subtle)' }} />

        {/* Session & Budget Status */}
        <section className="space-y-2">
          <h3 className="text-[12px] font-medium text-[var(--text-muted)]">
            会话状态与观测预算
          </h3>
          <dl className="space-y-1.5 text-[12.5px] tabular-nums">
            <div className="flex justify-between">
              <dt className="text-[var(--text-secondary)]">协议版本</dt>
              <dd className="font-mono text-[var(--text-primary)]">
                {meta?.agent.protocol ?? 'rinko.session/1'}
              </dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-[var(--text-secondary)]">进程内会话</dt>
              <dd className="font-mono text-[var(--text-primary)]">
                {sessionId ? `${sessionId.slice(0, 8)}… · ${sessionRuns.length} 轮` : '未建立'}
              </dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-[var(--text-secondary)]">观测预算</dt>
              <dd className="font-mono text-[var(--text-primary)]">
                {run ? `${run.credits} / 18 点` : '18 点 / 轮'}
              </dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-[var(--text-secondary)]">计价规则</dt>
              <dd className="text-[var(--text-primary)]">x₀=x₆ 计 1 点 · 否则 3 点</dd>
            </div>
          </dl>
        </section>

        <div className="h-px w-full" style={{ backgroundColor: 'var(--border-subtle)' }} />

        {/* Real Run Telemetry */}
        <section className="space-y-2">
          <h3 className="text-[12px] font-medium text-[var(--text-muted)]">
            当前学习状态与预测统计
          </h3>
          {!run ? (
            <p className="text-[12px] text-[var(--text-muted)]">
              尚未运行实验。在工作空间或实验室启动后将展示真实观测与学习统计。
            </p>
          ) : (
            <dl className="space-y-1.5 text-[12.5px] tabular-nums">
              <div className="flex justify-between">
                <dt className="text-[var(--text-secondary)]">预测准确率</dt>
                <dd className="font-mono font-medium text-[var(--text-primary)]">
                  {accuracy}% ({96 - run.errors} / 96)
                </dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-[var(--text-secondary)]">主动观测</dt>
                <dd className="font-mono text-[var(--text-primary)]">
                  {run.observations.length} 次
                </dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-[var(--text-secondary)]">表示项 / 证据</dt>
                <dd className="font-mono text-[var(--text-primary)]">
                  {run.terms.length} 项 / {run.evidence} 条
                </dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-[var(--text-secondary)]">轮次 / 种子</dt>
                <dd className="font-mono text-[var(--text-primary)]">
                  第 {run.round} 轮 · #{run.seed}
                </dd>
              </div>
            </dl>
          )}
        </section>

        <div className="h-px w-full" style={{ backgroundColor: 'var(--border-subtle)' }} />

        {/* Evidence Reference */}
        <section className="space-y-2">
          <h3 className="text-[12px] font-medium text-[var(--text-muted)]">实验依据</h3>
          <a
            href="/review"
            target="_blank"
            rel="noopener noreferrer"
            className="flex items-center justify-between rounded-[var(--radius-sm)] px-3 py-2 text-[12.5px] text-[var(--text-secondary)] transition-colors hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
            style={{ border: '1px solid var(--border-subtle)' }}
          >
            <span>打开原始 Triad 实验复核</span>
            <ExternalLink size={13} />
          </a>
        </section>
      </div>
    </aside>
  );
};
