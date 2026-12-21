import React, { useMemo } from 'react';
import { scaleLinear } from 'd3-scale';
import { line as d3Line } from 'd3-shape';
import { AlertCircle, ArrowUpRight, CheckCircle2, Database, Layers, ShieldAlert } from 'lucide-react';
import { useWorkspace } from '../context/WorkspaceContext';

export const GrowthView: React.FC = () => {
  const { sessionRuns, historyRuns, setActiveRunUid, setPage } = useWorkspace();

  const stats = useMemo(() => {
    const enginesUsed = new Set(historyRuns.map((r) => r.model));
    const totalAcc = historyRuns.reduce((acc, r) => acc + ((96 - r.errors) / 96) * 100, 0);
    const avgAcc = historyRuns.length ? totalAcc / historyRuns.length : null;
    const avgCredits = historyRuns.length
      ? historyRuns.reduce((acc, r) => acc + r.credits, 0) / historyRuns.length
      : null;
    const highErrorRuns = historyRuns.filter((r) => r.errors >= 32);
    return {
      enginesUsed: Array.from(enginesUsed),
      avgAcc,
      avgCredits,
      highErrorRuns,
    };
  }, [historyRuns]);

  const chartData = useMemo(() => {
    const slice = historyRuns.slice(-16);
    const w = 920;
    const h = 210;
    const pad = { top: 24, right: 30, bottom: 32, left: 52 };
    const xInset = 44;
    const xScale = scaleLinear()
      .domain([0, Math.max(1, slice.length - 1)])
      .range([pad.left + xInset, w - pad.right - xInset]);
    const yScale = scaleLinear().domain([0, 100]).range([h - pad.bottom, pad.top]);
    const pts = slice.map((r, i) => ({
      i,
      acc: ((96 - r.errors) / 96) * 100,
      model: r.model,
      seed: r.seed,
      round: r.round,
      uid: r.uid,
    }));
    const d =
      pts.length > 1
        ? d3Line<(typeof pts)[number]>()
            .x((p) => xScale(p.i))
            .y((p) => yScale(p.acc))(pts) ?? ''
        : '';
    return { w, h, pad, xScale, yScale, pts, d };
  }, [historyRuns]);

  return (
    <div className="mx-auto max-w-[1040px] px-4 sm:px-8 py-7 space-y-7">
      <header className="space-y-1.5">
        <h1 className="text-[24px] tracking-tight text-[var(--text-primary)]" style={{ fontWeight: 500 }}>
          成长中心
        </h1>
        <p className="text-[14px] text-[var(--text-secondary)] leading-relaxed">
          严谨区分会话内瞬时学习、跨会话本地记录、独立测试集验证与实际机制部署。单次准确率波动不代表通用自主进化。
        </p>
      </header>

      {/* Tier 1: 当前会话内的学习状态 (Open hairline columns) */}
      <section
        className="rounded-[var(--radius-lg)] p-5 space-y-4"
        style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)' }}
      >
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Layers size={16} className="text-[var(--accent)]" />
            <h2 className="text-[16px] font-medium text-[var(--text-primary)]">
              1. 当前会话内的学习状态
            </h2>
          </div>
          <span className="text-[12px] text-[var(--text-muted)]">进程内存 · 刷新或重置后清空</span>
        </div>

        {sessionRuns.length === 0 ? (
          <div className="py-4 text-center text-[13px] text-[var(--text-muted)]">
            当前尚未建立活跃实验会话。在工作空间或实验室运行任意任务后，此处将实时记录同会话下的连续学习轮次与表示累积。
          </div>
        ) : (
          <div
            className="grid grid-cols-2 sm:grid-cols-4 divide-y sm:divide-y-0 sm:divide-x text-[13px] tabular-nums"
            style={{ borderTop: '1px solid var(--border-subtle)', borderColor: 'var(--border-subtle)' }}
          >
            <div className="pt-3 sm:pr-4" style={{ borderColor: 'var(--border-subtle)' }}>
              <div className="text-[12px] text-[var(--text-muted)]">当前会话轮次</div>
              <div className="mt-1 font-mono text-[19px] font-medium">{sessionRuns.length} 轮</div>
            </div>
            <div className="pt-3 sm:px-4" style={{ borderColor: 'var(--border-subtle)' }}>
              <div className="text-[12px] text-[var(--text-muted)]">最新引擎 / 任务</div>
              <div className="mt-1 font-mono text-[15px] font-medium">
                {sessionRuns.at(-1)!.model} · {sessionRuns.at(-1)!.task}
              </div>
            </div>
            <div className="pt-3 sm:px-4" style={{ borderColor: 'var(--border-subtle)' }}>
              <div className="text-[12px] text-[var(--text-muted)]">最新生成表示项</div>
              <div className="mt-1 font-mono text-[19px] font-medium">
                {sessionRuns.at(-1)!.terms.length} 项
              </div>
            </div>
            <div className="pt-3 sm:pl-4" style={{ borderColor: 'var(--border-subtle)' }}>
              <div className="text-[12px] text-[var(--text-muted)]">证据计数 (evidence)</div>
              <div className="mt-1 font-mono text-[19px] font-medium">
                {sessionRuns.at(-1)!.evidence} 条
              </div>
            </div>
          </div>
        )}
      </section>

      {/* Tier 2: 跨会话保存的历史记录 (Open hairline columns + full-width D3 chart) */}
      <section
        className="rounded-[var(--radius-lg)] p-5 space-y-5"
        style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)' }}
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Database size={16} className="text-[var(--accent)]" />
            <h2 className="text-[16px] font-medium text-[var(--text-primary)]">
              2. 跨会话保存的本地历史记录
            </h2>
          </div>
          <span className="text-[12px] text-[var(--text-muted)]">
            浏览器本地复查归档（非可恢复模型权重）
          </span>
        </div>

        {historyRuns.length === 0 ? (
          <div className="py-4 text-center text-[13px] text-[var(--text-muted)]">
            暂无历史实验记录。
          </div>
        ) : (
          <>
            <div
              className="grid grid-cols-2 sm:grid-cols-4 divide-y sm:divide-y-0 sm:divide-x text-[13px] tabular-nums"
              style={{ borderTop: '1px solid var(--border-subtle)', borderColor: 'var(--border-subtle)' }}
            >
              <div className="pt-3 sm:pr-4" style={{ borderColor: 'var(--border-subtle)' }}>
                <div className="text-[12px] text-[var(--text-muted)]">已完成实验</div>
                <div className="mt-1 font-mono text-[19px] font-medium">{historyRuns.length} 次</div>
              </div>
              <div className="pt-3 sm:px-4" style={{ borderColor: 'var(--border-subtle)' }}>
                <div className="text-[12px] text-[var(--text-muted)]">历史平均准确率</div>
                <div className="mt-1 font-mono text-[19px] font-medium">
                  {stats.avgAcc !== null ? `${stats.avgAcc.toFixed(1)}%` : '—'}
                </div>
              </div>
              <div className="pt-3 sm:px-4" style={{ borderColor: 'var(--border-subtle)' }}>
                <div className="text-[12px] text-[var(--text-muted)]">平均预算消耗</div>
                <div className="mt-1 font-mono text-[19px] font-medium">
                  {stats.avgCredits !== null ? `${stats.avgCredits.toFixed(1)} / 18` : '—'}
                </div>
              </div>
              <div className="pt-3 sm:pl-4" style={{ borderColor: 'var(--border-subtle)' }}>
                <div className="text-[12px] text-[var(--text-muted)]">已使用引擎</div>
                <div className="mt-1 font-mono text-[13.5px] font-medium">
                  {stats.enginesUsed.length} / 6 ({stats.enginesUsed.join(', ')})
                </div>
              </div>
            </div>

            {chartData.pts.length > 0 && (
              <div className="pt-1">
                <div className="mb-1 flex items-center justify-between text-[12px] text-[var(--text-muted)]">
                  <span>最近 {chartData.pts.length} 次实验准确率轨迹</span>
                  <span>纵轴：准确率 (%) · 横轴：种子编号</span>
                </div>
                <svg viewBox={`0 0 ${chartData.w} ${chartData.h}`} className="w-full h-auto" role="img" aria-label="历史预测准确率变化">
                  {[0, 50, 100].map((tick) => (
                    <g key={tick}>
                      <line
                        x1={chartData.pad.left}
                        x2={chartData.w - chartData.pad.right}
                        y1={chartData.yScale(tick)}
                        y2={chartData.yScale(tick)}
                        stroke="var(--viz-grid)"
                        strokeDasharray={tick === 50 ? '4 4' : undefined}
                      />
                      <text
                        x={chartData.pad.left - 10}
                        y={chartData.yScale(tick) + 4}
                        textAnchor="end"
                        fill="var(--text-muted)"
                        fontSize="11"
                        fontFamily="var(--font-mono)"
                      >
                        {tick}%
                      </text>
                    </g>
                  ))}
                  {chartData.d && <path d={chartData.d} fill="none" stroke="var(--accent)" strokeWidth="2.2" />}
                  {chartData.pts.map((p) => {
                    const cx =
                      chartData.pts.length === 1
                        ? (chartData.pad.left + chartData.w - chartData.pad.right) / 2
                        : chartData.xScale(p.i);
                    const cy = chartData.yScale(p.acc);
                    return (
                      <g key={p.uid}>
                        <circle
                          cx={cx}
                          cy={cy}
                          r="4.5"
                          fill="var(--bg-surface)"
                          stroke="var(--accent)"
                          strokeWidth="2"
                        />
                        <text
                          x={cx}
                          y={cy - 10}
                          textAnchor="middle"
                          fill="var(--text-primary)"
                          fontSize="11"
                          fontFamily="var(--font-mono)"
                        >
                          {p.acc.toFixed(1)}%
                        </text>
                        <text
                          x={cx}
                          y={chartData.h - 9}
                          textAnchor="middle"
                          fill="var(--text-muted)"
                          fontSize="10.5"
                          fontFamily="var(--font-mono)"
                        >
                          #{p.seed}
                        </text>
                      </g>
                    );
                  })}
                </svg>
              </div>
            )}

            {/* 已记录的失败或高误差实验 */}
            <div
              className="space-y-2 pt-3"
              style={{ borderTop: '1px solid var(--border-subtle)' }}
            >
              <div className="flex items-center gap-1.5 text-[12.5px] font-medium text-[var(--text-secondary)]">
                <AlertCircle size={14} style={{ color: 'var(--viz-err)' }} />
                <span>已记录的高误差 / 负向实验（错题 ≥ 32 / 96）</span>
              </div>
              {stats.highErrorRuns.length === 0 ? (
                <p className="text-[12.5px] text-[var(--text-muted)]">
                  当前本地记录中暂无错题数 ≥ 32 的失败实验。
                </p>
              ) : (
                <div className="flex flex-wrap gap-2">
                  {stats.highErrorRuns.slice(-8).map((r) => (
                    <button
                      key={r.uid}
                      type="button"
                      onClick={() => {
                        setActiveRunUid(r.uid);
                        setPage('lab');
                      }}
                      className="rounded-[var(--radius-sm)] px-2.5 py-1.5 font-mono text-[12px] hover:bg-[var(--bg-hover)]"
                      style={{
                        backgroundColor: 'var(--viz-err-soft)',
                        border: '1px solid var(--viz-err)',
                      }}
                    >
                      {r.model} · {r.task} · 错 {r.errors}/96 (#{r.seed})
                    </button>
                  ))}
                </div>
              )}
            </div>
          </>
        )}
      </section>

      {/* Tier 3: 独立测试集验证的能力变化 */}
      <section
        className="rounded-[var(--radius-lg)] p-5 space-y-3"
        style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)' }}
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <ShieldAlert size={16} className="text-[var(--accent)]" />
            <h2 className="text-[16px] font-medium text-[var(--text-primary)]">
              3. 独立测试集验证的能力变化（原始研究结论）
            </h2>
          </div>
          <a
            href="/review"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 text-[12.5px] text-[var(--accent)] hover:underline"
          >
            <span>打开交互式实验复核</span>
            <ArrowUpRight size={13} />
          </a>
        </div>

        <p className="text-[13.5px] leading-relaxed text-[var(--text-secondary)]">
          根据《自主认知闭环与成本边界》对主卷（24 族 / 480 题）、确认卷（8 族 / 160 题）与八维挑战卷（8 族 / 160 题，共 445 个不同真值表）的跨族审计，裁决为{' '}
          <span className="font-mono font-medium text-[var(--text-primary)]">REVISE</span>：
        </p>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-[13px] tabular-nums">
            <thead>
              <tr
                className="text-[12px] text-[var(--text-muted)]"
                style={{ borderBottom: '1px solid var(--border-subtle)' }}
              >
                <th className="py-2 pr-4 font-medium">检验维度</th>
                <th className="py-2 pr-4 font-medium">主卷</th>
                <th className="py-2 pr-4 font-medium">确认卷</th>
                <th className="py-2 pr-4 font-medium">八维挑战卷</th>
                <th className="py-2 pr-4 font-medium">科学裁决</th>
              </tr>
            </thead>
            <tbody>
              <tr style={{ borderBottom: '1px solid var(--border-subtle)' }}>
                <td className="py-2 pr-4">空先验移植 A → C（每题部署费用）</td>
                <td className="py-2 pr-4 font-mono">42.31 → 42.70</td>
                <td className="py-2 pr-4 font-mono">27.23 → 27.54</td>
                <td className="py-2 pr-4 font-mono">43.66 → 44.10</td>
                <td className="py-2 pr-4 text-[var(--viz-err)]">净亏损（均值 −449.68）</td>
              </tr>
              <tr style={{ borderBottom: '1px solid var(--border-subtle)' }}>
                <td className="py-2 pr-4">同先验移植 B → D（每题部署费用）</td>
                <td className="py-2 pr-4 font-mono">42.90 → 42.65</td>
                <td className="py-2 pr-4 font-mono">27.41 → 27.60</td>
                <td className="py-2 pr-4 font-mono">44.83 → 44.41</td>
                <td className="py-2 pr-4 text-[var(--text-muted)]">未跨卷稳定通过</td>
              </tr>
              <tr>
                <td className="py-2 pr-4">两种干预均少错且节费的族数</td>
                <td className="py-2 pr-4 font-mono">3 / 24</td>
                <td className="py-2 pr-4 font-mono">0 / 8</td>
                <td className="py-2 pr-4 font-mono">2 / 8</td>
                <td className="py-2 pr-4 text-[var(--text-muted)]">未达验收要求 (20/24, 7/8)</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      {/* Tier 4: 已经部署的机制修改 */}
      <section
        className="rounded-[var(--radius-lg)] p-5 space-y-3"
        style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)' }}
      >
        <div className="flex items-center gap-2">
          <CheckCircle2 size={16} className="text-[var(--accent)]" />
          <h2 className="text-[16px] font-medium text-[var(--text-primary)]">
            4. 已经部署的机制修改
          </h2>
        </div>
        <ul className="space-y-2 text-[13.5px] text-[var(--text-secondary)] leading-relaxed">
          <li>
            • <strong className="font-medium text-[var(--text-primary)]">已验证并冻结的求解器</strong>：
            <span className="font-mono">tri / probe / court / kernel / rules / transplant</span> 六个算法模块通过 SHA-256 校验与参考输出回归锁定，未作篡改。
          </li>
          <li>
            • <strong className="font-medium text-[var(--text-primary)]">自主修改并部署算法（未启用）</strong>：
            当前系统仅在会话内更新评分程序权重或选择阈值，不具备跨会话修改自身源码并自动部署的能力。
          </li>
        </ul>
      </section>
    </div>
  );
};
