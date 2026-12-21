import React, { useState } from 'react';
import {
  Check,
  Copy,
  Download,
  ExternalLink,
  Play,
  RotateCcw,
  SlidersHorizontal,
  Star,
} from 'lucide-react';
import { useWorkspace } from '../context/WorkspaceContext';
import { LabVisualizations, type VizMode } from '../components/viz/LabVisualizations';

type DetailTab = 'predictions' | 'observations' | 'memory' | 'raw' | 'history';

const MODEL_NAMES: Record<string, string> = {
  tri: 'Triad · 在线构造',
  probe: 'Probe · 分歧实验',
  court: 'Court · 表示选择',
  kernel: 'Kernel · 核预测',
  rules: 'Rules · 规则搜索',
  transplant: 'Transplant · 冻结迁移',
};

const TASK_NAMES: Record<string, string> = {
  boundary: '边界判断',
  switch: '条件切换',
  pair: '三值组合',
};

export const LabView: React.FC = () => {
  const {
    activeRun,
    sessionRuns,
    historyRuns,
    setActiveRunUid,
    config,
    runExperiment,
    resetSession,
    busy,
    canContinueSession,
    inspectorOpen,
    setInspectorOpen,
    toggleStar,
    isStarred,
    errorMsg,
  } = useWorkspace();

  const [vizMode, setVizMode] = useState<VizMode>('matrix');
  const [tab, setTab] = useState<DetailTab>('predictions');
  const [selectedSample, setSelectedSample] = useState<number | null>(null);
  const [confirmReset, setConfirmReset] = useState(false);
  const [copiedRaw, setCopiedRaw] = useState(false);
  const [showInitial, setShowInitial] = useState(false);

  const exportRuns = () => {
    const payload = historyRuns.length > 0 ? historyRuns : activeRun ? [activeRun] : [];
    if (payload.length === 0) return;
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'rinko-runs.json';
    a.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 500);
  };

  const renderLearningState = () => {
    if (!activeRun) return null;
    const trace = activeRun.trace ?? {};
    const decodeMask = (mask: number) => {
      const axes: string[] = [];
      for (let i = 0; i < 8; i++) {
        if ((mask >> i) & 1) axes.push(`x${i}`);
      }
      return axes.length ? axes.join(', ') : '常数';
    };

    return (
      <div className="space-y-4">
        {/* Triad / Transplant Terms */}
        {activeRun.terms.length > 0 && (
          <div className="space-y-2">
            <div className="text-[12.5px] font-medium text-[var(--text-secondary)]">
              评分程序组合项 (terms, 共 {activeRun.terms.length} 项)
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-[13px] tabular-nums">
                <thead>
                  <tr
                    className="text-[12px] text-[var(--text-muted)]"
                    style={{ borderBottom: '1px solid var(--border-subtle)' }}
                  >
                    <th className="py-2 pr-4 font-medium">编号</th>
                    <th className="py-2 pr-4 font-medium">因子 A</th>
                    <th className="py-2 pr-4 font-medium">因子 B</th>
                    <th className="py-2 pr-4 font-medium">权重</th>
                  </tr>
                </thead>
                <tbody>
                  {activeRun.terms.map(([u, v, w], idx) => (
                    <tr
                      key={idx}
                      style={{ borderBottom: '1px solid var(--border-subtle)' }}
                    >
                      <td className="py-2 pr-4 font-mono text-[var(--text-muted)]">
                        #{idx + 7}
                      </td>
                      <td className="py-2 pr-4 font-mono">{u}</td>
                      <td className="py-2 pr-4 font-mono">{v}</td>
                      <td className="py-2 pr-4 font-mono">{w.toFixed(6)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* Solver-specific structured diagnostics */}
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3 text-[12.5px]">
          <div
            className="rounded-[var(--radius-sm)] p-3"
            style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)' }}
          >
            <div className="text-[11.5px] text-[var(--text-muted)]">引擎与证据计数</div>
            <div className="mt-1 font-mono text-[var(--text-primary)]">
              {activeRun.model} · evidence = {activeRun.evidence}
            </div>
          </div>

          {typeof trace.family === 'string' && (
            <div
              className="rounded-[var(--radius-sm)] p-3"
              style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)' }}
            >
              <div className="text-[11.5px] text-[var(--text-muted)]">Rules 胜出规则族与作用轴</div>
              <div className="mt-1 font-mono text-[var(--text-primary)]">
                {trace.family} · [{decodeMask(Number(trace.mask ?? 0))}]
              </div>
            </div>
          )}

          {typeof trace.support === 'number' && (
            <div
              className="rounded-[var(--radius-sm)] p-3"
              style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)' }}
            >
              <div className="text-[11.5px] text-[var(--text-muted)]">Kernel 最大后验支撑轴</div>
              <div className="mt-1 font-mono text-[var(--text-primary)]">
                [{decodeMask(trace.support)}] · mass={Number(trace.mass ?? 0).toFixed(4)}
              </div>
            </div>
          )}

          {typeof trace.take === 'boolean' && (
            <div
              className="rounded-[var(--radius-sm)] p-3"
              style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)' }}
            >
              <div className="text-[11.5px] text-[var(--text-muted)]">表示切换判定 (take)</div>
              <div className="mt-1 font-mono text-[var(--text-primary)]">
                {trace.take ? '采用新表示 (True)' : '保持旧表示 (False)'}
              </div>
            </div>
          )}

          {Array.isArray(trace.instruction) && (
            <div
              className="sm:col-span-2 rounded-[var(--radius-sm)] p-3"
              style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)' }}
            >
              <div className="text-[11.5px] text-[var(--text-muted)]">Triad 编译三值坐标指令</div>
              <div className="mt-1 font-mono text-[12px] text-[var(--text-primary)] break-all">
                {JSON.stringify(trace.instruction)}
              </div>
            </div>
          )}
        </div>
      </div>
    );
  };

  return (
    <div className="mx-auto max-w-[1160px] px-4 sm:px-8 py-6 space-y-6">
      {/* Compact Header Action Bar */}
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1
            className="text-[22px] tracking-tight text-[var(--text-primary)]"
            style={{ fontWeight: 500 }}
          >
            {activeRun
              ? `${MODEL_NAMES[activeRun.model] ?? activeRun.model} · ${TASK_NAMES[activeRun.task] ?? activeRun.task}`
              : `实验室 · ${MODEL_NAMES[config.model] ?? config.model}`}
          </h1>
          <p className="mt-0.5 text-[13px] text-[var(--text-secondary)]">
            {activeRun
              ? `第 ${activeRun.round} 轮 · 种子 ${activeRun.seed} · 绑定轴 (${activeRun.axes.join(', ')}) · 演示模拟任务`
              : '尚未加载实验结果，点击运行以执行真实的 Triad 本地推理'}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={busy}
            onClick={() => runExperiment()}
            className="inline-flex h-8 items-center gap-1.5 rounded-[var(--radius-sm)] px-3.5 text-[13px] font-medium"
            style={{
              backgroundColor: 'var(--accent)',
              color: 'var(--accent-fg)',
            }}
          >
            <Play size={13.5} />
            <span>
              {busy
                ? '推理中…'
                : canContinueSession
                  ? `运行第 ${(sessionRuns.at(-1)?.round ?? 0) + 1} 轮`
                  : '运行实验'}
            </span>
          </button>

          <button
            type="button"
            disabled={busy}
            onClick={() => runExperiment({ rounds: 3 })}
            className="inline-flex h-8 items-center gap-1.5 rounded-[var(--radius-sm)] px-3 text-[12.5px] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
            style={{ border: '1px solid var(--border-subtle)' }}
          >
            <span>连续 3 轮</span>
          </button>

          {activeRun && (
            <button
              type="button"
              onClick={() =>
                toggleStar({
                  id: `run-${activeRun.uid}`,
                  kind: 'run',
                  label: `${activeRun.model} · R${activeRun.round} (#${activeRun.seed})`,
                  sublabel: `${(((96 - activeRun.errors) / 96) * 100).toFixed(1)}%`,
                  payload: { uid: activeRun.uid },
                })
              }
              title="收藏此轮实验"
              className="inline-flex h-8 w-8 items-center justify-center rounded-[var(--radius-sm)] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]"
              style={{ border: '1px solid var(--border-subtle)' }}
            >
              <Star
                size={14}
                fill={isStarred(`run-${activeRun.uid}`) ? 'var(--accent)' : 'none'}
                style={{
                  color: isStarred(`run-${activeRun.uid}`) ? 'var(--accent)' : 'inherit',
                }}
              />
            </button>
          )}

          <button
            type="button"
            disabled={!activeRun && historyRuns.length === 0}
            onClick={exportRuns}
            title="导出运行记录 JSON（仅用于复查，非可恢复训练快照）"
            className="inline-flex h-8 items-center gap-1.5 rounded-[var(--radius-sm)] px-2.5 text-[12.5px] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]"
            style={{ border: '1px solid var(--border-subtle)' }}
          >
            <Download size={13.5} />
            <span className="hidden sm:inline">导出 JSON</span>
          </button>

          <div className="relative">
            <button
              type="button"
              onClick={() => setConfirmReset((v) => !v)}
              title="重置会话"
              className="inline-flex h-8 items-center gap-1 rounded-[var(--radius-sm)] px-2.5 text-[12.5px] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]"
              style={{ border: '1px solid var(--border-subtle)' }}
            >
              <RotateCcw size={13.5} />
              <span className="hidden sm:inline">重置</span>
            </button>
            {confirmReset && (
              <div
                className="absolute right-0 top-10 z-30 w-64 rounded-[var(--radius-md)] p-3 text-[12.5px]"
                style={{
                  backgroundColor: 'var(--bg-surface)',
                  border: '1px solid var(--border-strong)',
                  boxShadow: 'var(--shadow-popover)',
                }}
              >
                <p className="text-[var(--text-secondary)]">
                  将清空当前进程内学习会话，下次运行从第 1 轮开始。
                </p>
                <div className="mt-2.5 flex justify-end gap-2">
                  <button
                    type="button"
                    onClick={() => setConfirmReset(false)}
                    className="rounded px-2.5 py-1 text-[12px] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]"
                  >
                    取消
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      resetSession();
                      setConfirmReset(false);
                    }}
                    className="rounded px-2.5 py-1 text-[12px] font-medium"
                    style={{
                      backgroundColor: 'var(--accent)',
                      color: 'var(--accent-fg)',
                    }}
                  >
                    确认重置
                  </button>
                </div>
              </div>
            )}
          </div>

          <button
            type="button"
            onClick={() => setInspectorOpen(!inspectorOpen)}
            className="inline-flex h-8 items-center gap-1.5 rounded-[var(--radius-sm)] px-2.5 text-[12.5px] transition-colors"
            style={{
              backgroundColor: inspectorOpen ? 'var(--bg-active)' : 'transparent',
              color: inspectorOpen ? 'var(--accent)' : 'var(--text-secondary)',
              border: '1px solid var(--border-subtle)',
            }}
          >
            <SlidersHorizontal size={13.5} />
            <span>参数</span>
          </button>
        </div>
      </header>

      {errorMsg && (
        <div
          className="rounded-[var(--radius-sm)] px-3.5 py-2 text-[13px]"
          style={{
            backgroundColor: 'var(--viz-err-soft)',
            border: '1px solid var(--viz-err)',
            color: 'var(--text-primary)',
          }}
        >
          {errorMsg}
        </div>
      )}

      {!activeRun ? (
        <div
          className="flex flex-col items-center justify-center rounded-[var(--radius-lg)] py-16 px-6 text-center"
          style={{
            backgroundColor: 'var(--bg-surface)',
            border: '1px solid var(--border-subtle)',
          }}
        >
          <p className="text-[15px] text-[var(--text-primary)]" style={{ fontWeight: 500 }}>
            实验台尚未运行当前轮次
          </p>
          <p className="mt-1.5 max-w-md text-[13px] text-[var(--text-secondary)]">
            每轮从 16 个带标签样本开始，在 18 点观测预算内主动采样，并对 96 个未见测试样本进行二值预测。
          </p>
          <button
            type="button"
            disabled={busy}
            onClick={() => runExperiment()}
            className="mt-5 inline-flex items-center gap-2 rounded-full px-5 py-2 text-[13.5px] font-medium"
            style={{ backgroundColor: 'var(--accent)', color: 'var(--accent-fg)' }}
          >
            <Play size={14} />
            <span>立即运行第 1 轮</span>
          </button>
        </div>
      ) : (
        <>
          {/* Compact Tabular Metrics Strip (No 4-card colorful KPI clichés) */}
          <div
            className="grid grid-cols-2 sm:grid-cols-4 divide-y sm:divide-y-0 sm:divide-x rounded-[var(--radius-md)]"
            style={{
              backgroundColor: 'var(--bg-surface)',
              border: '1px solid var(--border-subtle)',
              borderColor: 'var(--border-subtle)',
            }}
          >
            <div className="px-4 py-3" style={{ borderColor: 'var(--border-subtle)' }}>
              <div className="text-[12px] text-[var(--text-muted)]">预测准确率</div>
              <div className="mt-0.5 font-mono text-[20px] font-medium tabular-nums">
                {(((96 - activeRun.errors) / 96) * 100).toFixed(1)}%
              </div>
            </div>
            <div className="px-4 py-3" style={{ borderColor: 'var(--border-subtle)' }}>
              <div className="text-[12px] text-[var(--text-muted)]">正确 / 错误</div>
              <div className="mt-0.5 font-mono text-[20px] font-medium tabular-nums">
                {96 - activeRun.errors} <span className="text-[13px] text-[var(--text-muted)]">/ {activeRun.errors}</span>
              </div>
            </div>
            <div className="px-4 py-3" style={{ borderColor: 'var(--border-subtle)' }}>
              <div className="text-[12px] text-[var(--text-muted)]">主动观测</div>
              <div className="mt-0.5 font-mono text-[20px] font-medium tabular-nums">
                {activeRun.observations.length} <span className="text-[13px] text-[var(--text-muted)]">次</span>
              </div>
            </div>
            <div className="px-4 py-3" style={{ borderColor: 'var(--border-subtle)' }}>
              <div className="text-[12px] text-[var(--text-muted)]">预算消耗</div>
              <div className="mt-0.5 font-mono text-[20px] font-medium tabular-nums">
                {activeRun.credits} <span className="text-[13px] text-[var(--text-muted)]">/ 18</span>
              </div>
            </div>
          </div>

          {/* Primary Scientific Visualization Section */}
          <section
            className="rounded-[var(--radius-lg)] p-4 sm:p-5 space-y-4"
            style={{
              backgroundColor: 'var(--bg-surface)',
              border: '1px solid var(--border-subtle)',
            }}
          >
            <div
              className="flex items-center justify-between gap-3 pb-2"
              style={{ borderBottom: '1px solid var(--border-subtle)' }}
            >
              <div className="flex items-center gap-4 overflow-x-auto whitespace-nowrap">
                {(
                  [
                    ['matrix', '预测矩阵'],
                    ['grouping', '样本分组'],
                    ['distribution', '正误分布'],
                    ['trend', '多轮准确率'],
                    ['budget', '预算成本'],
                    ['orbit', '经典轨道'],
                  ] as Array<[VizMode, string]>
                ).map(([id, label]) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setVizMode(id)}
                    className="relative shrink-0 pb-2 text-[13px] transition-colors"
                    style={{
                      color: vizMode === id ? 'var(--accent)' : 'var(--text-secondary)',
                      fontWeight: vizMode === id ? 500 : 400,
                      borderBottom:
                        vizMode === id ? '2px solid var(--accent)' : '2px solid transparent',
                      marginBottom: '-9px',
                    }}
                  >
                    {label}
                  </button>
                ))}
              </div>

              <a
                href="/review"
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex shrink-0 items-center gap-1 text-[12px] text-[var(--text-muted)] hover:text-[var(--text-primary)]"
              >
                <span>实验复核</span>
                <ExternalLink size={12} />
              </a>
            </div>

            <LabVisualizations
              run={activeRun}
              sessionRuns={sessionRuns}
              mode={vizMode}
              selectedIdx={selectedSample}
              onSelectSample={setSelectedSample}
            />

            {/* Selected Sample Inspector Readout */}
            {selectedSample !== null && activeRun.inputs[selectedSample] && (
              <div
                className="flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-sm)] px-3.5 py-2 text-[12.5px] font-mono tabular-nums"
                style={{
                  backgroundColor: 'var(--bg-canvas)',
                  border: '1px solid var(--border-subtle)',
                }}
              >
                <span>
                  样本 #{String(selectedSample + 1).padStart(2, '0')} · 八维输入 [
                  {activeRun.inputs[selectedSample].join(' ')}]
                </span>
                <span>
                  预测 {activeRun.predictions[selectedSample]} / 实际{' '}
                  {activeRun.labels[selectedSample]} ·{' '}
                  {activeRun.predictions[selectedSample] === activeRun.labels[selectedSample]
                    ? '● 正确'
                    : '◇ 错误'}
                </span>
              </div>
            )}
          </section>

          {/* Bottom 5-Tab Research Panel */}
          <section
            className="rounded-[var(--radius-lg)] overflow-hidden"
            style={{
              backgroundColor: 'var(--bg-surface)',
              border: '1px solid var(--border-subtle)',
            }}
          >
            <div
              className="flex flex-wrap items-center justify-between gap-2 px-4 py-3"
              style={{ borderBottom: '1px solid var(--border-subtle)' }}
            >
              <div className="flex flex-wrap gap-1">
                {(
                  [
                    ['predictions', '预测结果'],
                    ['observations', '主动观测'],
                    ['memory', '学习状态'],
                    ['raw', '原始输出'],
                    ['history', '运行历史'],
                  ] as Array<[DetailTab, string]>
                ).map(([id, label]) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setTab(id)}
                    className="rounded-[var(--radius-sm)] px-3 py-1 text-[13px] transition-colors"
                    style={{
                      backgroundColor: tab === id ? 'var(--bg-active)' : 'transparent',
                      color: tab === id ? 'var(--accent)' : 'var(--text-secondary)',
                      fontWeight: tab === id ? 500 : 400,
                    }}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            <div className="p-4">
              {tab === 'predictions' && (
                <div className="max-h-[340px] overflow-auto">
                  <table className="w-full text-left text-[13px] tabular-nums">
                    <thead>
                      <tr
                        className="text-[12px] text-[var(--text-muted)]"
                        style={{ borderBottom: '1px solid var(--border-subtle)' }}
                      >
                        <th className="py-2 pr-4 font-medium">样本</th>
                        <th className="py-2 pr-4 font-medium">八维输入 (x₀..x₇)</th>
                        <th className="py-2 pr-4 font-medium">预测</th>
                        <th className="py-2 pr-4 font-medium">实际</th>
                        <th className="py-2 pr-4 font-medium">判定</th>
                      </tr>
                    </thead>
                    <tbody>
                      {activeRun.inputs.map((vec, i) => {
                        const ok = activeRun.predictions[i] === activeRun.labels[i];
                        return (
                          <tr
                            key={i}
                            onClick={() => setSelectedSample(i)}
                            className="cursor-pointer transition-colors hover:bg-[var(--bg-hover)]"
                            style={{ borderBottom: '1px solid var(--border-subtle)' }}
                          >
                            <td className="py-1.5 pr-4 font-mono text-[var(--text-muted)]">
                              #{String(i + 1).padStart(2, '0')}
                            </td>
                            <td className="py-1.5 pr-4 font-mono tracking-wider">
                              {vec.join(' ')}
                            </td>
                            <td className="py-1.5 pr-4 font-mono">{activeRun.predictions[i]}</td>
                            <td className="py-1.5 pr-4 font-mono">{activeRun.labels[i]}</td>
                            <td
                              className="py-1.5 pr-4 font-mono"
                              style={{ color: ok ? 'var(--viz-ok)' : 'var(--viz-err)' }}
                            >
                              {ok ? '● 正确' : '◇ 错误'}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}

              {tab === 'observations' && (
                <div className="space-y-4">
                  {activeRun.observations.length === 0 ? (
                    <p className="text-[13px] text-[var(--text-muted)]">
                      本轮没有发起额外主动观测。
                    </p>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-[13px] tabular-nums">
                        <thead>
                          <tr
                            className="text-[12px] text-[var(--text-muted)]"
                            style={{ borderBottom: '1px solid var(--border-subtle)' }}
                          >
                            <th className="py-2 pr-4 font-medium">次序</th>
                            <th className="py-2 pr-4 font-medium">八维输入</th>
                            <th className="py-2 pr-4 font-medium">轴关系</th>
                            <th className="py-2 pr-4 font-medium">标签</th>
                            <th className="py-2 pr-4 font-medium">费用</th>
                            <th className="py-2 pr-4 font-medium">剩余预算</th>
                          </tr>
                        </thead>
                        <tbody>
                          {activeRun.observations.map((o, idx) => (
                            <tr
                              key={idx}
                              style={{ borderBottom: '1px solid var(--border-subtle)' }}
                            >
                              <td className="py-2 pr-4 font-mono text-[var(--text-muted)]">
                                {String(idx + 1).padStart(2, '0')}
                              </td>
                              <td className="py-2 pr-4 font-mono tracking-wider">
                                {o.input.join(' ')}
                              </td>
                              <td className="py-2 pr-4 text-[12px] text-[var(--text-secondary)]">
                                {o.input[0] === o.input[6] ? 'x₀ = x₆' : 'x₀ ≠ x₆'}
                              </td>
                              <td className="py-2 pr-4 font-mono">{o.label}</td>
                              <td className="py-2 pr-4 font-mono">{o.price}</td>
                              <td className="py-2 pr-4 font-mono">{o.left}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}

                  <div>
                    <button
                      type="button"
                      onClick={() => setShowInitial((v) => !v)}
                      className="text-[12.5px] text-[var(--accent)] hover:underline"
                    >
                      {showInitial ? '收起初始 16 个已标注样本' : '查看初始 16 个已标注样本 (x₀ = x₆)'}
                    </button>
                    {showInitial && (
                      <div className="mt-2 grid grid-cols-2 sm:grid-cols-4 gap-1.5 font-mono text-[11.5px]">
                        {activeRun.initial.map(([vec, y], idx) => (
                          <div
                            key={idx}
                            className="rounded px-2 py-1"
                            style={{
                              backgroundColor: 'var(--bg-canvas)',
                              border: '1px solid var(--border-subtle)',
                            }}
                          >
                            [{vec.join(' ')}] → {y}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              )}

              {tab === 'memory' && renderLearningState()}

              {tab === 'raw' && (
                <div className="space-y-2">
                  <div className="flex items-center justify-between text-[12px] text-[var(--text-muted)]">
                    <span>
                      注：原始输出与导出 JSON 仅作实验复查与归档，不等于可恢复的求解器训练快照。
                    </span>
                    <button
                      type="button"
                      onClick={() => {
                        navigator.clipboard?.writeText(JSON.stringify(activeRun, null, 2));
                        setCopiedRaw(true);
                        window.setTimeout(() => setCopiedRaw(false), 1500);
                      }}
                      className="inline-flex items-center gap-1 rounded px-2 py-1 text-[12px] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]"
                    >
                      {copiedRaw ? <Check size={13} /> : <Copy size={13} />}
                      <span>{copiedRaw ? '已复制' : '复制 JSON'}</span>
                    </button>
                  </div>
                  <pre
                    className="max-h-[320px] overflow-auto rounded-[var(--radius-sm)] p-3 font-mono text-[12px]"
                    style={{
                      backgroundColor: 'var(--bg-canvas)',
                      border: '1px solid var(--border-subtle)',
                    }}
                  >
                    {JSON.stringify(activeRun, null, 2)}
                  </pre>
                </div>
              )}

              {tab === 'history' && (
                <div className="max-h-[340px] overflow-auto">
                  {historyRuns.length === 0 ? (
                    <p className="text-[13px] text-[var(--text-muted)]">暂无运行历史。</p>
                  ) : (
                    <table className="w-full text-left text-[13px] tabular-nums">
                      <thead>
                        <tr
                          className="text-[12px] text-[var(--text-muted)]"
                          style={{ borderBottom: '1px solid var(--border-subtle)' }}
                        >
                          <th className="py-2 pr-4 font-medium">轮次</th>
                          <th className="py-2 pr-4 font-medium">引擎</th>
                          <th className="py-2 pr-4 font-medium">任务</th>
                          <th className="py-2 pr-4 font-medium">种子</th>
                          <th className="py-2 pr-4 font-medium">正确</th>
                          <th className="py-2 pr-4 font-medium">预算</th>
                          <th className="py-2 pr-4 font-medium"></th>
                        </tr>
                      </thead>
                      <tbody>
                        {[...historyRuns].reverse().map((r) => (
                          <tr
                            key={r.uid}
                            style={{ borderBottom: '1px solid var(--border-subtle)' }}
                          >
                            <td className="py-2 pr-4 font-mono">第 {r.round} 轮</td>
                            <td className="py-2 pr-4">{r.model}</td>
                            <td className="py-2 pr-4">{TASK_NAMES[r.task] ?? r.task}</td>
                            <td className="py-2 pr-4 font-mono">{r.seed}</td>
                            <td className="py-2 pr-4 font-mono">{96 - r.errors} / 96</td>
                            <td className="py-2 pr-4 font-mono">{r.credits}</td>
                            <td className="py-2 pr-4">
                              <button
                                type="button"
                                onClick={() => setActiveRunUid(r.uid)}
                                className="text-[12.5px] text-[var(--accent)] hover:underline"
                              >
                                回看
                              </button>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  )}
                </div>
              )}
            </div>
          </section>
        </>
      )}
    </div>
  );
};
