import React, { useMemo, useState } from 'react';
import { scaleLinear } from 'd3-scale';
import { line as d3Line } from 'd3-shape';
import type { RunRecord } from '../../types/rinko';

export type VizMode = 'matrix' | 'grouping' | 'distribution' | 'trend' | 'budget' | 'orbit';

interface Props {
  run: RunRecord;
  sessionRuns: RunRecord[];
  mode: VizMode;
  selectedIdx: number | null;
  onSelectSample: (idx: number) => void;
}

const ShapeDot: React.FC<{ ok: boolean; size?: number }> = ({ ok, size = 7 }) =>
  ok ? (
    <svg width={size} height={size} viewBox="0 0 10 10" aria-hidden="true">
      <circle cx="5" cy="5" r="3.4" fill="var(--viz-ok)" />
    </svg>
  ) : (
    <svg width={size} height={size} viewBox="0 0 10 10" aria-hidden="true">
      <rect
        x="2.3"
        y="2.3"
        width="5.4"
        height="5.4"
        transform="rotate(45 5 5)"
        fill="none"
        stroke="var(--viz-err)"
        strokeWidth="1.5"
      />
    </svg>
  );

export const LabVisualizations: React.FC<Props> = ({
  run,
  sessionRuns,
  mode,
  selectedIdx,
  onSelectSample,
}) => {
  const [matrixFilter, setMatrixFilter] = useState<'all' | 'ok' | 'err' | 'p1' | 'p0'>('all');
  const [groupBy, setGroupBy] = useState<'axes06' | 'x1'>('axes06');
  const [hoverInfo, setHoverInfo] = useState<{
    idx: number;
    text: string;
  } | null>(null);

  const orbitPts = useMemo(() => {
    const out: Array<{ idx: number; x: number; y: number; ok: boolean }> = [];
    const angles = [-18, 18, -3];
    const rxs = [232, 232, 282];
    const rys = [86, 86, 108];
    [0, 1, 2].forEach((g) => {
      const a = (angles[g] * Math.PI) / 180;
      const rx = rxs[g];
      const ry = rys[g];
      const ids = run.inputs
        .map((_, i) => i)
        .filter((i) => run.inputs[i][1] === g)
        .sort((i, j) =>
          run.inputs[i].join('').localeCompare(run.inputs[j].join(''))
        );
      ids.forEach((idx, k) => {
        const t = (2 * Math.PI * (k + g * 0.31)) / Math.max(1, ids.length);
        const c = Math.cos(a);
        const s = Math.sin(a);
        const x = 360 + c * rx * Math.cos(t) - s * ry * Math.sin(t);
        const y = 148 + s * rx * Math.cos(t) + c * ry * Math.sin(t);
        out.push({
          idx,
          x,
          y,
          ok: run.predictions[idx] === run.labels[idx],
        });
      });
    });
    return out;
  }, [run]);

  // 1. Prediction Matrix (16 x 6 = 96 samples in evaluation order)
  if (mode === 'matrix') {
    const filtered = run.inputs.map((_, idx) => {
      const ok = run.predictions[idx] === run.labels[idx];
      const pred = run.predictions[idx];
      if (matrixFilter === 'ok') return ok;
      if (matrixFilter === 'err') return !ok;
      if (matrixFilter === 'p1') return pred === 1;
      if (matrixFilter === 'p0') return pred === 0;
      return true;
    });

    return (
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2 text-[12px]">
          <div className="flex items-center gap-1.5 overflow-x-auto pb-0.5">
            {(
              [
                ['all', '全部 96'],
                ['ok', `正确 ${96 - run.errors}`],
                ['err', `错误 ${run.errors}`],
                ['p1', '预测为 1'],
                ['p0', '预测为 0'],
              ] as const
            ).map(([k, lbl]) => (
              <button
                key={k}
                type="button"
                onClick={() => setMatrixFilter(k)}
                className="shrink-0 rounded-full px-2.5 py-0.5 text-[12px] transition-colors"
                style={{
                  backgroundColor: matrixFilter === k ? 'var(--bg-active)' : 'transparent',
                  color: matrixFilter === k ? 'var(--accent)' : 'var(--text-secondary)',
                  border: '1px solid var(--border-subtle)',
                }}
              >
                {lbl}
              </button>
            ))}
          </div>
          <span className="text-[11.5px] text-[var(--text-muted)]">
            按评测顺序 #01 – #96 排列（16 × 6 矩阵，x₀ ≠ x₆）
          </span>
        </div>

        <div className="grid grid-cols-8 sm:grid-cols-12 md:grid-cols-16 gap-1.5">
          {run.inputs.map((vec, idx) => {
            const ok = run.predictions[idx] === run.labels[idx];
            const pred = run.predictions[idx];
            const visible = filtered[idx];
            const picked = selectedIdx === idx;
            return (
              <button
                key={idx}
                type="button"
                onClick={() => onSelectSample(idx)}
                onMouseEnter={() =>
                  setHoverInfo({
                    idx,
                    text: `#${String(idx + 1).padStart(2, '0')} · [${vec.join(' ')}] · 预测 ${pred} / 实际 ${run.labels[idx]}`,
                  })
                }
                onMouseLeave={() => setHoverInfo(null)}
                aria-label={`样本 ${idx + 1}，预测 ${pred}，实际 ${run.labels[idx]}`}
                className="group relative flex h-9 flex-col items-center justify-center rounded-[6px] font-mono text-[11px] tabular-nums transition-all"
                style={{
                  opacity: visible ? 1 : 0.18,
                  backgroundColor: ok ? 'var(--viz-ok-soft)' : 'var(--viz-err-soft)',
                  border: picked
                    ? '1.5px solid var(--text-primary)'
                    : ok
                      ? '1px solid var(--border-subtle)'
                      : '1.25px solid var(--viz-err)',
                  color: 'var(--text-primary)',
                }}
              >
                <span className="flex items-center gap-1 leading-none">
                  <ShapeDot ok={ok} size={7} />
                  <span className="text-[10px] opacity-85">{pred}</span>
                </span>
                <span className="mt-0.5 text-[9.5px] text-[var(--text-muted)]">
                  {String(idx + 1).padStart(2, '0')}
                </span>
              </button>
            );
          })}
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 pt-1 text-[12px] text-[var(--text-muted)]">
          <div className="flex items-center gap-4">
            <span className="inline-flex items-center gap-1.5">
              <ShapeDot ok={true} size={8} /> 预测正确
            </span>
            <span className="inline-flex items-center gap-1.5">
              <ShapeDot ok={false} size={8} /> 预测错误（双形编码，非红绿依赖）
            </span>
          </div>
          <span className="font-mono text-[11.5px] tabular-nums">
            {hoverInfo ? hoverInfo.text : '悬停或点选网格单元查看 8 维输入'}
          </span>
        </div>
      </div>
    );
  }

  // 2. Sample Grouping View (flattened hairline rows)
  if (mode === 'grouping') {
    const groups = new Map<string, number[]>();
    run.inputs.forEach((vec, idx) => {
      const key =
        groupBy === 'axes06' ? `(x₀=${vec[0]}, x₆=${vec[6]})` : `x₁ = ${vec[1]}`;
      const list = groups.get(key) ?? [];
      list.push(idx);
      groups.set(key, list);
    });
    const sortedKeys = Array.from(groups.keys()).sort();

    return (
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2 text-[12px]">
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setGroupBy('axes06')}
              className="rounded-full px-2.5 py-0.5"
              style={{
                backgroundColor: groupBy === 'axes06' ? 'var(--bg-active)' : 'transparent',
                color: groupBy === 'axes06' ? 'var(--accent)' : 'var(--text-secondary)',
                border: '1px solid var(--border-subtle)',
              }}
            >
              按绑定轴对 (x₀, x₆) 分组
            </button>
            <button
              type="button"
              onClick={() => setGroupBy('x1')}
              className="rounded-full px-2.5 py-0.5"
              style={{
                backgroundColor: groupBy === 'x1' ? 'var(--bg-active)' : 'transparent',
                color: groupBy === 'x1' ? 'var(--accent)' : 'var(--text-secondary)',
                border: '1px solid var(--border-subtle)',
              }}
            >
              按第二坐标 x₁ ∈ {'{0, 1, 2}'} 分组
            </button>
          </div>
          <span className="text-[11.5px] text-[var(--text-muted)]">
            {groupBy === 'axes06'
              ? 'x₀ ≠ x₆ 的 6 个对称破缺子空间分层'
              : '按第二坐标 x₁ 三值切片分层'}
          </span>
        </div>

        <div className="divide-y" style={{ borderColor: 'var(--border-subtle)' }}>
          {sortedKeys.map((key) => {
            const ids = groups.get(key) ?? [];
            const okCount = ids.filter((i) => run.predictions[i] === run.labels[i]).length;
            const pct = ids.length ? ((okCount / ids.length) * 100).toFixed(1) : '0.0';
            return (
              <div key={key} className="py-3 first:pt-1 last:pb-1" style={{ borderColor: 'var(--border-subtle)' }}>
                <div className="mb-2 flex items-center justify-between text-[12px]">
                  <span className="font-mono font-medium text-[var(--text-primary)]">
                    {key}
                  </span>
                  <span className="font-mono tabular-nums text-[var(--text-secondary)]">
                    正确 {okCount} / {ids.length} ({pct}%)
                  </span>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {ids.map((idx) => {
                    const ok = run.predictions[idx] === run.labels[idx];
                    const picked = selectedIdx === idx;
                    return (
                      <button
                        key={idx}
                        type="button"
                        onClick={() => onSelectSample(idx)}
                        title={`#${idx + 1} [${run.inputs[idx].join(' ')}] 预测 ${run.predictions[idx]} / 实际 ${run.labels[idx]}`}
                        className="inline-flex h-7 min-w-[38px] items-center justify-center gap-1 rounded px-1.5 font-mono text-[10.5px] tabular-nums"
                        style={{
                          backgroundColor: ok ? 'var(--viz-ok-soft)' : 'var(--viz-err-soft)',
                          border: picked
                            ? '1.5px solid var(--text-primary)'
                            : ok
                              ? '1px solid var(--border-subtle)'
                              : '1px solid var(--viz-err)',
                          color: 'var(--text-primary)',
                        }}
                      >
                        <ShapeDot ok={ok} size={6} />
                        <span>{idx + 1}</span>
                      </button>
                    );
                  })}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    );
  }

  // 3. Correct/Error Distribution + 2x2 Confusion Matrix + 8-Axis Marginal Profile
  if (mode === 'distribution') {
    let tp = 0;
    let tn = 0;
    let fp = 0;
    let fn = 0;
    for (let i = 0; i < run.inputs.length; i++) {
      const p = run.predictions[i];
      const y = run.labels[i];
      if (p === 1 && y === 1) tp++;
      else if (p === 0 && y === 0) tn++;
      else if (p === 1 && y === 0) fp++;
      else fn++;
    }

    const axisProfiles = Array.from({ length: 8 }, (_, axis) => {
      return [0, 1, 2].map((val) => {
        let total = 0;
        let err = 0;
        for (let i = 0; i < run.inputs.length; i++) {
          if (run.inputs[i][axis] === val) {
            total++;
            if (run.predictions[i] !== run.labels[i]) err++;
          }
        }
        return { val, total, err, rate: total ? err / total : 0 };
      });
    });

    return (
      <div className="grid gap-6 lg:grid-cols-[248px_1fr]">
        {/* 2x2 Confusion Matrix */}
        <div className="space-y-2.5">
          <div className="text-[12.5px] font-medium text-[var(--text-secondary)]">
            二分类混淆矩阵 (N = 96)
          </div>
          <div className="grid grid-cols-2 gap-2 font-mono tabular-nums">
            <div
              className="rounded-[var(--radius-sm)] p-3"
              style={{ backgroundColor: 'var(--viz-ok-soft)', border: '1px solid var(--border-subtle)' }}
            >
              <div className="text-[11px] text-[var(--text-secondary)]">真阳 TP (1/1)</div>
              <div className="mt-1 text-[20px] font-medium">{tp}</div>
            </div>
            <div
              className="rounded-[var(--radius-sm)] p-3"
              style={{ backgroundColor: 'var(--viz-err-soft)', border: '1px solid var(--viz-err)' }}
            >
              <div className="text-[11px] text-[var(--text-secondary)]">假阳 FP (1/0)</div>
              <div className="mt-1 text-[20px] font-medium">{fp}</div>
            </div>
            <div
              className="rounded-[var(--radius-sm)] p-3"
              style={{ backgroundColor: 'var(--viz-err-soft)', border: '1px solid var(--viz-err)' }}
            >
              <div className="text-[11px] text-[var(--text-secondary)]">假阴 FN (0/1)</div>
              <div className="mt-1 text-[20px] font-medium">{fn}</div>
            </div>
            <div
              className="rounded-[var(--radius-sm)] p-3"
              style={{ backgroundColor: 'var(--viz-ok-soft)', border: '1px solid var(--border-subtle)' }}
            >
              <div className="text-[11px] text-[var(--text-secondary)]">真阴 TN (0/0)</div>
              <div className="mt-1 text-[20px] font-medium">{tn}</div>
            </div>
          </div>
          <p className="text-[11.5px] leading-relaxed text-[var(--text-muted)]">
            正确 {tp + tn} · 错误 {fp + fn}。以双色阶与边框语义区分，不依赖红绿颜色。
          </p>
        </div>

        {/* 8-Axis Marginal Error Rate Profile (open small-multiples without heavy borders) */}
        <div className="space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="text-[12.5px] font-medium text-[var(--text-secondary)]">
              八维坐标边际错误率剖面 (x₀..x₇ ∈ {'{0,1,2}'})
            </span>
            <span className="text-[11.5px] text-[var(--text-muted)]">
              x₀, x₆ 为绑定轴
            </span>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-x-5 gap-y-4 pt-1">
            {axisProfiles.map((vals, axis) => (
              <div
                key={axis}
                className="pt-2"
                style={{ borderTop: '1px solid var(--border-subtle)' }}
              >
                <div className="mb-1.5 flex items-center justify-between font-mono text-[11.5px]">
                  <span className="font-medium text-[var(--text-primary)]">
                    x{axis}
                    {(axis === 0 || axis === 6) && (
                      <span className="ml-1 text-[10px] text-[var(--accent)]">轴</span>
                    )}
                  </span>
                  <span className="text-[10.5px] text-[var(--text-muted)]">错/总</span>
                </div>
                <div className="space-y-1">
                  {vals.map((item) => (
                    <div key={item.val} className="space-y-0.5">
                      <div className="flex justify-between font-mono text-[10.5px] tabular-nums text-[var(--text-secondary)]">
                        <span>={item.val}</span>
                        <span>
                          {item.err}/{item.total}
                        </span>
                      </div>
                      <div
                        className="h-1.5 w-full overflow-hidden rounded-full"
                        style={{ backgroundColor: 'var(--bg-subtle)' }}
                      >
                        <div
                          className="h-full rounded-full"
                          style={{
                            width: `${Math.round(item.rate * 100)}%`,
                            backgroundColor:
                              item.rate > 0.25 ? 'var(--viz-err)' : 'var(--viz-ok)',
                          }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    );
  }

  // 4. Multi-Round Accuracy Trend (Full-width SVG with inner X inset & 50% baseline annotation)
  if (mode === 'trend') {
    const series = sessionRuns.length > 0 ? sessionRuns : [run];
    const w = 920;
    const h = 240;
    const pad = { top: 24, right: 30, bottom: 34, left: 52 };
    const xInset = 44;
    const xScale = scaleLinear()
      .domain([0, Math.max(1, series.length - 1)])
      .range([pad.left + xInset, w - pad.right - xInset]);
    const yScale = scaleLinear().domain([0, 100]).range([h - pad.bottom, pad.top]);

    const pts = series.map((r, i) => ({
      i,
      round: r.round,
      acc: ((96 - r.errors) / 96) * 100,
      errors: r.errors,
      seed: r.seed,
      uid: r.uid,
    }));

    const pathD =
      pts.length > 1
        ? d3Line<(typeof pts)[number]>()
            .x((d) => xScale(d.i))
            .y((d) => yScale(d.acc))(pts) ?? ''
        : '';

    return (
      <div className="space-y-2">
        <div className="flex items-center justify-between text-[12px] text-[var(--text-secondary)]">
          <span>当前会话多轮准确率变化（共 {series.length} 轮）</span>
          <span className="text-[11.5px] text-[var(--text-muted)]">
            纵轴：测试集准确率 (%) · 横轴：会话轮次与种子
          </span>
        </div>
        <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto" role="img" aria-label="多轮准确率变化图">
          {[0, 25, 50, 75, 100].map((tick) => (
            <g key={tick}>
              <line
                x1={pad.left}
                x2={w - pad.right}
                y1={yScale(tick)}
                y2={yScale(tick)}
                stroke="var(--viz-grid)"
                strokeDasharray={tick === 50 ? '4 4' : undefined}
              />
              <text
                x={pad.left - 10}
                y={yScale(tick) + 4}
                textAnchor="end"
                fill="var(--text-muted)"
                fontSize="11"
                fontFamily="var(--font-mono)"
              >
                {tick}%
              </text>
            </g>
          ))}
          <text
            x={w - pad.right}
            y={yScale(50) - 6}
            textAnchor="end"
            fill="var(--text-muted)"
            fontSize="10.5"
          >
            随机基线 50%
          </text>
          {pathD && (
            <path d={pathD} fill="none" stroke="var(--accent)" strokeWidth="2.2" />
          )}
          {pts.map((p) => {
            const x = series.length === 1 ? (pad.left + w - pad.right) / 2 : xScale(p.i);
            const y = yScale(p.acc);
            const isActive = p.uid === run.uid;
            return (
              <g key={p.uid}>
                <circle
                  cx={x}
                  cy={y}
                  r={isActive ? 6 : 4.5}
                  fill={isActive ? 'var(--accent)' : 'var(--bg-surface)'}
                  stroke="var(--accent)"
                  strokeWidth="2"
                />
                <text
                  x={x}
                  y={y - 12}
                  textAnchor="middle"
                  fill="var(--text-primary)"
                  fontSize="11.5"
                  fontFamily="var(--font-mono)"
                >
                  {p.acc.toFixed(1)}%
                </text>
                <text
                  x={x}
                  y={h - 10}
                  textAnchor="middle"
                  fill="var(--text-muted)"
                  fontSize="11"
                  fontFamily="var(--font-mono)"
                >
                  R{p.round} (#{p.seed})
                </text>
              </g>
            );
          })}
        </svg>
      </div>
    );
  }

  // 5. Budget & Observation Cost Step Chart (Full-width SVG, inner padding, cost-coded segments)
  if (mode === 'budget') {
    const obs = run.observations;
    const steps = [{ step: 0, left: 18, price: 0, sameAxis: true }];
    obs.forEach((o, idx) => {
      steps.push({
        step: idx + 1,
        left: o.left,
        price: o.price,
        sameAxis: o.input[0] === o.input[6],
      });
    });

    const w = 920;
    const h = 240;
    const pad = { top: 26, right: 30, bottom: 34, left: 52 };
    const xInset = 44;
    const xScale = scaleLinear()
      .domain([0, Math.max(1, steps.length - 1)])
      .range([pad.left + xInset, w - pad.right - xInset]);
    const yScale = scaleLinear().domain([0, 18]).range([h - pad.bottom, pad.top]);

    return (
      <div className="space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2 text-[12px] text-[var(--text-secondary)]">
          <span>
            第 {run.round} 轮预算消耗曲线（已用 {run.credits} / 18 点，主动观测 {obs.length} 次）
          </span>
          <span className="text-[11.5px] text-[var(--text-muted)]">
            ● 同轴观测 (x₀=x₆, 1点) · ◇ 跨轴观测 (x₀≠x₆, 3点)
          </span>
        </div>
        {obs.length === 0 ? (
          <div
            className="flex h-40 items-center justify-center rounded-[var(--radius-sm)] text-[13px] text-[var(--text-muted)]"
            style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)' }}
          >
            本轮未发起额外观测，剩余预算保持 18 点。
          </div>
        ) : (
          <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto" role="img" aria-label="预算消耗曲线">
            <text
              x={pad.left - 10}
              y={pad.top - 10}
              textAnchor="end"
              fill="var(--text-muted)"
              fontSize="10"
            >
              剩余点
            </text>
            {[0, 6, 12, 18].map((tick) => (
              <g key={tick}>
                <line
                  x1={pad.left}
                  x2={w - pad.right}
                  y1={yScale(tick)}
                  y2={yScale(tick)}
                  stroke="var(--viz-grid)"
                />
                <text
                  x={pad.left - 10}
                  y={yScale(tick) + 4}
                  textAnchor="end"
                  fill="var(--text-muted)"
                  fontSize="11"
                  fontFamily="var(--font-mono)"
                >
                  {tick}
                </text>
              </g>
            ))}
            {steps.slice(1).map((s, idx) => {
              const prev = steps[idx];
              return (
                <line
                  key={`seg-${s.step}`}
                  x1={xScale(prev.step)}
                  y1={yScale(prev.left)}
                  x2={xScale(s.step)}
                  y2={yScale(s.left)}
                  stroke={s.sameAxis ? 'var(--viz-ok)' : 'var(--viz-err)'}
                  strokeWidth="2.2"
                />
              );
            })}
            {steps.map((s) => {
              const x = xScale(s.step);
              const y = yScale(s.left);
              return (
                <g key={s.step}>
                  {s.step === 0 || s.sameAxis ? (
                    <circle
                      cx={x}
                      cy={y}
                      r={5}
                      fill="var(--viz-ok)"
                      stroke="var(--bg-surface)"
                      strokeWidth="1.6"
                    />
                  ) : (
                    <rect
                      x={x - 4.5}
                      y={y - 4.5}
                      width={9}
                      height={9}
                      transform={`rotate(45 ${x} ${y})`}
                      fill="var(--viz-err)"
                      stroke="var(--bg-surface)"
                      strokeWidth="1.6"
                    />
                  )}
                  <text
                    x={x}
                    y={h - 10}
                    textAnchor="middle"
                    fill="var(--text-muted)"
                    fontSize="10.5"
                    fontFamily="var(--font-mono)"
                  >
                    {s.step === 0 ? '初' : `#${s.step}`}
                  </text>
                </g>
              );
            })}
          </svg>
        )}
      </div>
    );
  }

  // 6. Optional Legacy Orbit View (Calm hairline geometry, explicit coordinate meaning)
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2 text-[12px] text-[var(--text-muted)]">
        <span>
          经典轨道视图（可选）：三条轨道对应第二坐标 x₁ ∈ {'{0,1,2}'}，沿轨道按八维输入字典序排列（空间距离不代表数学度量）。
        </span>
      </div>
      <svg viewBox="0 0 720 296" className="w-full max-h-[296px]" role="img" aria-label="经典轨道分布图">
        {[
          { a: -18, rx: 232, ry: 86 },
          { a: 18, rx: 232, ry: 86 },
          { a: -3, rx: 282, ry: 108 },
        ].map((ring, idx) => (
          <ellipse
            key={idx}
            cx="360"
            cy="148"
            rx={ring.rx}
            ry={ring.ry}
            transform={`rotate(${ring.a} 360 148)`}
            fill="none"
            stroke="var(--viz-grid)"
            strokeWidth="1.1"
            strokeDasharray={idx === 2 ? '3 5' : undefined}
          />
        ))}
        <circle cx="360" cy="148" r="7" fill="var(--accent)" fillOpacity="0.25" />
        <circle cx="360" cy="148" r="3" fill="var(--accent)" />
        {orbitPts.map((p) => {
          const picked = selectedIdx === p.idx;
          return p.ok ? (
            <circle
              key={p.idx}
              cx={p.x}
              cy={p.y}
              r={picked ? 6.2 : 4.3}
              fill="var(--viz-ok)"
              stroke={picked ? 'var(--text-primary)' : 'var(--bg-surface)'}
              strokeWidth={picked ? 1.8 : 1}
              className="cursor-pointer"
              onClick={() => onSelectSample(p.idx)}
            />
          ) : (
            <rect
              key={p.idx}
              x={p.x - (picked ? 5.2 : 4)}
              y={p.y - (picked ? 5.2 : 4)}
              width={picked ? 10.4 : 8}
              height={picked ? 10.4 : 8}
              transform={`rotate(45 ${p.x} ${p.y})`}
              fill="var(--viz-err)"
              stroke={picked ? 'var(--text-primary)' : 'var(--bg-surface)'}
              strokeWidth={picked ? 1.8 : 1}
              className="cursor-pointer"
              onClick={() => onSelectSample(p.idx)}
            />
          );
        })}
      </svg>
    </div>
  );
};
