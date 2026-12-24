import React, { useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Atom,
  BookMarked,
  CheckCircle2,
  Compass,
  Play,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Trash2,
  Upload,
} from 'lucide-react';
import { useWorkspace } from '../context/WorkspaceContext';

type ScienceTab = 'physics' | 'math' | 'library';

interface PhysicsPreset {
  id: string;
  name: string;
  true_formula: string;
  target_dim: string;
  variables: Array<{ name: string; dim: string }>;
}

interface MathPreset {
  id: string;
  name: string;
  kind: string;
  summary: string;
}

interface DiscoveryEvidence {
  executed: boolean;
  candidate: boolean;
  validated: boolean;
  persisted: boolean;
  reason: string;
  p_value: number | null;
  holdout_skill: number | null;
}

const numeric = (n: number | null | undefined) =>
  typeof n === 'number' && Number.isFinite(n) ? Number(n.toPrecision(5)).toString() : '未计算';

function DiscoveryReview({ output }: { output: Record<string, any> }) {
  const { result } = output;
  const evidence: DiscoveryEvidence | undefined = result?.evidence;
  const validated = evidence?.validated === true && result.status === 'DISCOVERED';
  const stages = [
    ['接口执行', evidence?.executed, '已完成', '未完成'],
    ['候选公式', evidence?.candidate, '已生成', '无候选'],
    ['独立验证', evidence?.validated, '通过', '未通过'],
    ['持久化', evidence?.persisted, '已写入', '未写入'],
  ] as const;
  return (
    <div role="status" aria-label="物理研究证据" className="space-y-3">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="text-[12px] text-[var(--text-muted)]">
            {output.preset ? output.preset.name : '自定义观测'}
            {output.preset?.true_formula && ' · 基准真值 ' + output.preset.true_formula}
          </div>
          <h2 className="mt-1 text-[16px] font-medium" style={{ color: validated ? 'var(--viz-ok)' : 'var(--text-primary)' }}>
            {validated ? '独立验证通过' : result.status === 'MISSING_CONSTANT' ? '缺少有量纲常数' : '证据不足，暂不确认规律'}
          </h2>
          {evidence?.candidate && (
            <p className="mt-1 break-all font-mono text-[15px]">{result.sympy_expr || result.formula}</p>
          )}
        </div>
        <span className="rounded-full bg-[var(--bg-active)] px-3 py-1 font-mono text-[12px] text-[var(--text-secondary)]">
          {result.status} · {result.method}
        </span>
      </div>
      <dl className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        {stages.map(([title, value, yes, no]) => (
          <div key={title} className="rounded-[var(--radius-sm)] bg-[var(--bg-canvas)] px-3 py-2">
            <dt className="text-[12px] text-[var(--text-muted)]">{title}</dt>
            <dd className="mt-1 text-[13px] font-medium" style={{color: value ? 'var(--viz-ok)' : 'var(--text-secondary)'}}>
              {value === undefined ? '未报告' : value ? yes : no}
            </dd>
          </div>
        ))}
      </dl>
      <p className="text-[13px] leading-relaxed">{evidence?.reason || '未收到验证依据。'}</p>
      <div className="flex flex-wrap gap-x-5 gap-y-1 text-[12px] tabular-nums text-[var(--text-secondary)]">
        <span>拟合 R²　{numeric(result.r2)}</span>
        <span>留出得分　{numeric(evidence?.holdout_skill)}</span>
        <span>p 值　{numeric(evidence?.p_value)}</span>
      </div>
    </div>
  );
}

interface ParetoPt {
  formula: string;
  dl: number;
  mse: number;
  mdl_score: number;
  r2: number;
}

export const ScienceView: React.FC = () => {
  const { setEmblemState } = useWorkspace();
  const [tab, setTab] = useState<ScienceTab>('physics');
  const [physicsPresets, setPhysicsPresets] = useState<PhysicsPreset[]>([]);
  const [mathPresets, setMathPresets] = useState<MathPreset[]>([]);
  const [selectedPhysics, setSelectedPhysics] = useState('pendulum_t');
  const [selectedMath, setSelectedMath] = useState('sum_squares');
  const [noiseStd, setNoiseStd] = useState(0.01);
  const [seed, setSeed] = useState(727);
  const [saveVerified, setSaveVerified] = useState(false);
  const [customText, setCustomText] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [physicsOutput, setPhysicsOutput] = useState<Record<string, any> | null>(null);
  const [mathOutput, setMathOutput] = useState<Record<string, any> | null>(null);
  const [libraryState, setLibraryState] = useState<Record<string, any> | null>(null);
  const [transferOutput, setTransferOutput] = useState<Record<string, any> | null>(null);
  const [evolutionOutput, setEvolutionOutput] = useState<Record<string, any> | null>(null);

  const loadLibrary = async () => {
    try {
      const r = await fetch('/api/science/library');
      if (r.ok) {
        setLibraryState(await r.json());
      }
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    fetch('/api/science/presets')
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (data) {
          setPhysicsPresets(data.physics ?? []);
          setMathPresets(data.math ?? []);
        }
      })
      .catch(() => {});
    loadLibrary();
  }, []);

  const runTheorize = async (mode: string, extra: Record<string, any> = {}) => {
    setBusy(true);
    setError(null);
    setEmblemState('computing');
    if (mode !== 'blind_transfer' && mode !== 'evolution_eval') setPhysicsOutput(null);
    try {
      const resp = await fetch('/api/science/theorize', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          preset_id: selectedPhysics,
          noise_std: noiseStd,
          seed,
          ...extra,
          mode,
          record_to_library: saveVerified && (mode === 'feynman' || mode === 'custom'),
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || '请求失败');
      if (mode === 'blind_transfer') {
        setTransferOutput(data.result);
      } else if (mode === 'evolution_eval') {
        setEvolutionOutput(data.result);
      } else {
        setPhysicsOutput(data);
      }
      await loadLibrary();
      setEmblemState(data.result?.evidence?.validated === true && data.result.status === 'DISCOVERED'
        ? 'verified' : 'completed');
    } catch (e: any) {
      setError(e?.message || '运行失败');
      setEmblemState('error');
    } finally {
      setBusy(false);
    }
  };

  const runCustom = () => {
    try {
      const input = JSON.parse(customText);
      if (!Array.isArray(input?.X) || !Array.isArray(input.y) || !Array.isArray(input.var_specs)) {
        setError('请提供观测矩阵 X、目标列 y 和变量说明 var_specs。');
        setPhysicsOutput(null);
        return;
      }
      void runTheorize('custom', {
        X: input.X, y: input.y, var_specs: input.var_specs, target_dim: input.target_dim ?? '1',
        task_name: input.task_name || 'custom', noise_std: input.noise_std ?? null,
      });
    } catch {
      setPhysicsOutput(null);
      setError('观测数据的 JSON 格式不完整。');
    }
  };

  const runProve = async (presetId: string = selectedMath) => {
    setBusy(true);
    setError(null);
    setEmblemState('thinking');
    try {
      const resp = await fetch('/api/science/prove', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ preset_id: presetId }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || '证明引擎错误');
      setMathOutput(data.result);
      setEmblemState(data.result?.certificate?.is_proved ? 'verified' : 'completed');
    } catch (e: any) {
      setError(e?.message || '证明运行失败');
      setEmblemState('error');
    } finally {
      setBusy(false);
    }
  };

  const consolidateLibrary = async () => {
    setBusy(true);
    setError(null);
    try {
      const resp = await fetch('/api/science/consolidate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({}),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || '整理失败');
      setLibraryState(data.library);
    } catch (e: any) {
      setError(e?.message || '整理失败');
    } finally {
      setBusy(false);
    }
  };

  const resetLibrary = async () => {
    setBusy(true);
    try {
      const resp = await fetch('/api/science/library/reset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({}),
      });
      if (resp.ok) {
        setLibraryState(await resp.json());
      }
    } finally {
      setBusy(false);
    }
  };

  const handleImportLib = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    e.target.value = '';
    if (!f) return;
    setBusy(true);
    setError(null);
    try {
      if (f.size > 262144) {
        throw new Error('知识库文件超过 256 KiB 配额上限');
      }
      const text = await f.text();
      let parsed: unknown;
      try {
        parsed = JSON.parse(text);
      } catch {
        throw new Error('导入文件不是合法的 JSON 格式');
      }
      const resp = await fetch('/api/science/library/import', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(parsed),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        throw new Error((data as any).error || `导入失败 (HTTP ${resp.status})`);
      }
      setLibraryState(data);
      setEmblemState('verified');
    } catch (err: any) {
      setError(err?.message || '导入失败');
      setEmblemState('error');
    } finally {
      setBusy(false);
    }
  };

  const exportLibrary = () => {
    if (!libraryState) return;
    const blob = new Blob([JSON.stringify(libraryState, null, 2)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'rinko-science-library.json';
    a.click();
    window.setTimeout(() => URL.revokeObjectURL(a.href), 500);
  };

  const paretoPoints: ParetoPt[] = physicsOutput?.result?.pareto_frontier ?? [];

  return (
    <div className="mx-auto max-w-[1120px] px-4 sm:px-8 py-6 space-y-6">
      <header className="flex flex-wrap items-start justify-between gap-4">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <Atom size={19} className="text-[var(--accent)]" />
            <h1 className="text-[24px] tracking-tight text-[var(--text-primary)]" style={{ fontWeight: 500 }}>
              Rinko v3 · 物理与数学自主发现引擎
            </h1>
          </div>
          <p className="text-[13.5px] text-[var(--text-secondary)]">
            Buckingham Π 量纲约简 · Weak-SINDy 微分动力学 · SVD 守恒律发明 · VoI 主动破缺 · Z3 形式化归纳证明 · Wake-Sleep MDL 库
          </p>
        </div>

        <div className="flex items-center gap-1.5 rounded-[var(--radius-md)] p-1" style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)' }}>
          {([
            ['physics', '物理发现与主动破缺'],
            ['math', '数学猜想与 Z3 证明'],
            ['library', 'MDL 概念创造库'],
          ] as Array<[ScienceTab, string]>).map(([id, label]) => (
            <button
              key={id}
              type="button"
              onClick={() => setTab(id)}
              className="rounded-[var(--radius-sm)] px-3 py-1.5 text-[12.5px] transition-colors"
              style={{
                backgroundColor: tab === id ? 'var(--bg-active)' : 'transparent',
                color: tab === id ? 'var(--text-primary)' : 'var(--text-secondary)',
                fontWeight: tab === id ? 500 : 400,
              }}
            >
              {label}
            </button>
          ))}
        </div>
      </header>

      {error && (
        <div
          className="flex items-center gap-2 rounded-[var(--radius-md)] px-4 py-2.5 text-[13px]"
          style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--viz-err)', color: 'var(--viz-err)' }}
        >
          <AlertTriangle size={15} />
          <span>{error}</span>
        </div>
      )}

      {tab === 'physics' && (
        <div className="space-y-5">
          {/* Control Panel */}
          <section
            className="rounded-[var(--radius-lg)] p-5 space-y-4"
            style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)' }}
          >
            <div className="grid gap-3 sm:grid-cols-4">
              <label className="block space-y-1 sm:col-span-2">
                <span className="text-[12px] text-[var(--text-secondary)]">费曼物理定律基准 (22 项)</span>
                <select
                  value={selectedPhysics}
                  onChange={(e) => setSelectedPhysics(e.target.value)}
                  className="w-full rounded-[var(--radius-sm)] px-2.5 py-2 text-[13px] outline-none"
                  style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)' }}
                >
                  {physicsPresets.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block space-y-1">
                <span className="text-[12px] text-[var(--text-secondary)]">观测噪声 σ</span>
                <input
                  type="number"
                  step="0.005"
                  min="0"
                  max="0.1"
                  value={noiseStd}
                  onChange={(e) => setNoiseStd(Number(e.target.value))}
                  className="w-full rounded-[var(--radius-sm)] px-2.5 py-2 font-mono text-[13px] outline-none"
                  style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)' }}
                />
              </label>

              <label className="block space-y-1">
                <span className="text-[12px] text-[var(--text-secondary)]">随机种子</span>
                <input
                  type="number"
                  value={seed}
                  onChange={(e) => setSeed(Number(e.target.value))}
                  className="w-full rounded-[var(--radius-sm)] px-2.5 py-2 font-mono text-[13px] outline-none"
                  style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)' }}
                />
              </label>
            </div>

            <label className="flex items-center gap-2 text-[13px] text-[var(--text-secondary)]">
              <input type="checkbox" checked={saveVerified} disabled={busy} onChange={(e) => setSaveVerified(e.target.checked)} />
              独立验证通过后写入本地知识库
            </label>
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                disabled={busy}
                onClick={() => runTheorize('feynman')}
                className="inline-flex items-center gap-1.5 rounded-[var(--radius-sm)] px-3.5 py-2 text-[13px] font-medium text-white"
                style={{ backgroundColor: 'var(--accent)' }}
              >
                <Play size={14} />
                运行量纲约简 + 符号发现
              </button>
              <button
                type="button"
                disabled={busy}
                onClick={() => runTheorize('missing_constant')}
                className="inline-flex items-center gap-1.5 rounded-[var(--radius-sm)] px-3 py-2 text-[12.5px] hover:bg-[var(--bg-hover)]"
                style={{ border: '1px solid var(--border-subtle)' }}
              >
                <AlertTriangle size={13.5} className="text-[var(--accent)]" />
                缺失常数证明 (漏掉 G)
              </button>
              <button
                type="button"
                disabled={busy}
                onClick={() => runTheorize('pendulum_ode')}
                className="inline-flex items-center gap-1.5 rounded-[var(--radius-sm)] px-3 py-2 text-[12.5px] hover:bg-[var(--bg-hover)]"
                style={{ border: '1px solid var(--border-subtle)' }}
              >
                <Activity size={13.5} className="text-[var(--accent)]" />
                Weak-SINDy 单摆 ODE + 能量守恒
              </button>
              <button
                type="button"
                disabled={busy}
                onClick={() => runTheorize('active_vs_uniform')}
                className="inline-flex items-center gap-1.5 rounded-[var(--radius-sm)] px-3 py-2 text-[12.5px] hover:bg-[var(--bg-hover)]"
                style={{ border: '1px solid var(--border-subtle)' }}
              >
                <Compass size={13.5} className="text-[var(--accent)]" />
                VoI 主动破缺 vs 随机采样
              </button>
              <button
                type="button"
                disabled={busy}
                onClick={() => runTheorize('earth_to_mars')}
                className="inline-flex items-center gap-1.5 rounded-[var(--radius-sm)] px-3 py-2 text-[12.5px] hover:bg-[var(--bg-hover)]"
                style={{ border: '1px solid var(--border-subtle)' }}
              >
                <RefreshCw size={13.5} className="text-[var(--accent)]" />
                地球→火星 3 次重标定
              </button>
            </div>
            <details className="text-[13px] text-[var(--text-secondary)]">
              <summary className="cursor-pointer">验证自定义观测</summary>
              <p className="mt-2">可在首页直接提交自然语言和观测。这里也可用 JSON 复核物理引擎，X 每行对应 y 中的一个值。</p>
              <textarea
                aria-label="自定义物理观测 JSON" rows={4} value={customText}
                onChange={(e) => setCustomText(e.target.value)}
                placeholder='{"X":[[1],[2],[3]],"y":[1,4,9],"var_specs":[{"name":"x","dim":"1"}],"target_dim":"1"}'
                className="my-2 w-full rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-2 font-mono text-xs"
              />
              <button type="button" disabled={busy || !customText.trim()} onClick={runCustom}
                className="rounded-[var(--radius-sm)] bg-[var(--accent)] px-3 py-2 text-white">检验观测</button>
            </details>
          </section>

          {/* Physics Results */}
          {physicsOutput && ['feynman', 'custom'].includes(physicsOutput.mode) && (
            <section
              className="rounded-[var(--radius-lg)] p-5 space-y-4"
              style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)' }}
            >
              <DiscoveryReview output={physicsOutput} />

              {physicsOutput.result.buckingham && (
                <div
                  className="grid gap-3 sm:grid-cols-3 rounded-[var(--radius-md)] p-3.5 text-[12.5px]"
                  style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)' }}
                >
                  <div>
                    <div className="text-[var(--text-muted)]">Buckingham Π 无量纲维数</div>
                    <div className="mt-0.5 font-mono text-[var(--text-primary)]">
                      k = {physicsOutput.result.buckingham.n_pi} (rank {physicsOutput.result.buckingham.rank})
                    </div>
                  </div>
                  <div>
                    <div className="text-[var(--text-muted)]">Π 坐标群</div>
                    <div className="mt-0.5 font-mono text-[var(--text-primary)]">
                      {physicsOutput.result.buckingham.pi_names?.join(', ') || '0 个自由 Π (完全锁定)'}
                    </div>
                  </div>
                  <div>
                    <div className="text-[var(--text-muted)]">目标缩放因子</div>
                    <div className="mt-0.5 font-mono text-[var(--text-primary)]">
                      {physicsOutput.result.buckingham.target_scale_expr}
                    </div>
                  </div>
                </div>
              )}

              {paretoPoints.length > 0 && (
                <div className="space-y-2">
                  <div className="text-[12.5px] font-medium text-[var(--text-secondary)]">
                    复杂度-误差 Pareto 前沿 (DL bits vs MSE)
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left font-mono text-[12px]">
                      <thead>
                        <tr style={{ borderBottom: '1px solid var(--border-subtle)' }} className="text-[var(--text-muted)]">
                          <th className="py-1.5 pr-4">候选公式</th>
                          <th className="py-1.5 pr-4">DL (bits)</th>
                          <th className="py-1.5 pr-4">MSE</th>
                          <th className="py-1.5">MDL Score</th>
                        </tr>
                      </thead>
                      <tbody>
                        {paretoPoints.map((pt, idx) => (
                          <tr key={idx} style={{ borderBottom: '1px solid var(--border-subtle)' }}>
                            <td className="py-1.5 pr-4">{pt.formula}</td>
                            <td className="py-1.5 pr-4">{pt.dl}</td>
                            <td className="py-1.5 pr-4">{Number.isFinite(pt.mse) ? pt.mse.toExponential(3) : '未计算'}</td>
                            <td className="py-1.5">{pt.mdl_score}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </section>
          )}

          {physicsOutput && physicsOutput.mode === 'missing_constant' && (
            <section
              className="rounded-[var(--radius-lg)] p-5 space-y-2"
              style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)' }}
            >
              <div className="font-mono text-[14px] font-medium text-[var(--accent)]">
                {physicsOutput.result.status} · 维度不可达证明
              </div>
              <p className="text-[13px] text-[var(--text-primary)]">{physicsOutput.result.witness?.message}</p>
              <div className="font-mono text-[12px] text-[var(--text-secondary)]">
                缺失量纲: [{physicsOutput.result.witness?.deficit_dim}] · 建议补充常数:{' '}
                {physicsOutput.result.witness?.suggested_constants?.join(' | ')}
              </div>
            </section>
          )}

          {physicsOutput && physicsOutput.mode === 'pendulum_ode' && (
            <section
              className="rounded-[var(--radius-lg)] p-5 space-y-3"
              style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)' }}
            >
              <div className="text-[15px] font-medium text-[var(--text-primary)]">
                Weak-SINDy 无数值求导动力学辨识 + SVD 机械能守恒量发明
              </div>
              <div className="grid gap-3 sm:grid-cols-2 font-mono text-[12.5px]">
                {Object.entries(physicsOutput.result.weak_sindy?.equations ?? {}).map(([v, info]: [string, any]) => (
                  <div
                    key={v}
                    className="rounded-[var(--radius-md)] p-3"
                    style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)' }}
                  >
                    <div className="text-[var(--text-primary)]">{info.equation}</div>
                    <div className="mt-1 text-[11.5px] text-[var(--text-muted)]">Weak R² = {info.weak_r2}</div>
                  </div>
                ))}
              </div>
              <div className="space-y-1.5">
                <div className="text-[12.5px] font-medium text-[var(--text-secondary)]">SVD 零空间守恒量</div>
                {(physicsOutput.result.conservation?.invariants ?? []).map((inv: any, idx: number) => (
                  <div
                    key={idx}
                    className="rounded-[var(--radius-sm)] px-3 py-2 font-mono text-[12.5px]"
                    style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)' }}
                  >
                    C(θ, ω) = {inv.formula} · 奇异值比 {inv.singular_ratio}
                  </div>
                ))}
              </div>
            </section>
          )}

          {physicsOutput && physicsOutput.mode === 'active_vs_uniform' && (
            <section
              className="rounded-[var(--radius-lg)] p-5 space-y-3"
              style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)' }}
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="text-[15px] font-medium text-[var(--text-primary)]">
                  VoI 主动对称破缺实验 (相对论动能 vs 牛顿动能)
                </div>
                <span className="rounded-full px-3 py-1 font-mono text-[12px]" style={{ backgroundColor: 'var(--bg-active)', color: 'var(--viz-ok)' }}>
                  节省预算 {(physicsOutput.result.budget_savings_ratio * 100).toFixed(1)}%
                </span>
              </div>
              <div className="grid gap-3 sm:grid-cols-2 text-[13px] font-mono">
                <div className="rounded-[var(--radius-md)] p-3" style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)' }}>
                  <div>VoI 主动选点: {physicsOutput.result.active.winner}</div>
                  <div className="text-[var(--text-secondary)]">
                    花费 {physicsOutput.result.active.total_cost} · {physicsOutput.result.active.n_queries} 次查询 · {physicsOutput.result.active.stop_reason}
                  </div>
                </div>
                <div className="rounded-[var(--radius-md)] p-3" style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)' }}>
                  <div>均匀随机采样: {physicsOutput.result.uniform.winner}</div>
                  <div className="text-[var(--text-secondary)]">
                    花费 {physicsOutput.result.uniform.total_cost} · {physicsOutput.result.uniform.n_queries} 次查询
                  </div>
                </div>
              </div>
            </section>
          )}

          {physicsOutput && physicsOutput.mode === 'earth_to_mars' && (
            <section
              className="rounded-[var(--radius-lg)] p-5 space-y-2"
              style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)' }}
            >
              <div className="font-mono text-[15px] font-medium text-[var(--text-primary)]">
                Tier-2 参数漂移快速重标定 ({physicsOutput.result.mode}) · 仅消耗 {physicsOutput.result.queries} 次观测
              </div>
              <div className="font-mono text-[13px] text-[var(--text-secondary)]">
                锁死结构 {physicsOutput.result.formula} · g: {physicsOutput.result.old_params?.[0]} →{' '}
                <span className="text-[var(--viz-ok)]">{physicsOutput.result.new_params?.[0]}</span> (火星真值 3.71)
              </div>
            </section>
          )}
        </div>
      )}

      {tab === 'math' && (
        <div className="space-y-5">
          <section
            className="rounded-[var(--radius-lg)] p-5 space-y-4"
            style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)' }}
          >
            <div className="grid gap-3 sm:grid-cols-3">
              <label className="block space-y-1 sm:col-span-2">
                <span className="text-[12px] text-[var(--text-secondary)]">数学猜想-反例-证明基准</span>
                <select
                  value={selectedMath}
                  onChange={(e) => setSelectedMath(e.target.value)}
                  className="w-full rounded-[var(--radius-sm)] px-2.5 py-2 text-[13px] outline-none"
                  style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)' }}
                >
                  {mathPresets.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.name}
                    </option>
                  ))}
                </select>
              </label>

              <div className="flex items-end">
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => runProve(selectedMath)}
                  className="inline-flex w-full items-center justify-center gap-1.5 rounded-[var(--radius-sm)] px-3.5 py-2 text-[13px] font-medium text-white"
                  style={{ backgroundColor: 'var(--accent)' }}
                >
                  <ShieldCheck size={14} />
                  运行猜想与形式化验证
                </button>
              </div>
            </div>
          </section>

          {mathOutput?.certificate && (
            <section
              className="rounded-[var(--radius-lg)] p-5 space-y-4"
              style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)' }}
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="font-mono text-[16px] font-medium text-[var(--text-primary)]">
                  {mathOutput.certificate.statement}
                </div>
                <span
                  className="inline-flex items-center gap-1.5 rounded-full px-3 py-1 font-mono text-[12px]"
                  style={{
                    backgroundColor: 'var(--bg-active)',
                    color: mathOutput.certificate.is_proved
                      ? 'var(--viz-ok)'
                      : mathOutput.certificate.status === 'REFUTED'
                        ? 'var(--viz-err)'
                        : 'var(--accent)',
                  }}
                >
                  {mathOutput.certificate.is_proved ? <CheckCircle2 size={13} /> : <AlertTriangle size={13} />}
                  {mathOutput.certificate.status} ({mathOutput.certificate.engine})
                </span>
              </div>

              {mathOutput.certificate.precondition && (
                <div className="font-mono text-[12.5px] text-[var(--accent)]">
                  前置条件 Q(x): {mathOutput.certificate.precondition}
                </div>
              )}

              {mathOutput.certificate.singularities?.length > 0 && (
                <div className="font-mono text-[12.5px] text-[var(--viz-err)]">
                  奇点排除集: {JSON.stringify(mathOutput.certificate.singularities)}
                </div>
              )}

              {typeof mathOutput.certificate.dof === 'number' && (
                <div className="font-mono text-[12px] text-[var(--text-muted)]">
                  经验拟合留出自由度 (dof): {mathOutput.certificate.dof}
                </div>
              )}

              {mathOutput.certificate.counterexamples?.length > 0 && (
                <div
                  className="rounded-[var(--radius-md)] p-3 font-mono text-[12.5px]"
                  style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--viz-err)' }}
                >
                  捕获反例: {JSON.stringify(mathOutput.certificate.counterexamples)}
                </div>
              )}

              {mathOutput.certificate.obligations?.length > 0 && (
                <div className="space-y-1.5">
                  <div className="text-[12.5px] font-medium text-[var(--text-secondary)]">形式化证明义务</div>
                  {mathOutput.certificate.obligations.map((ob: any, i: number) => (
                    <div
                      key={i}
                      className="flex items-center justify-between rounded-[var(--radius-sm)] px-3 py-2 font-mono text-[12px]"
                      style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)' }}
                    >
                      <span>{ob.name || ob.goal}</span>
                      <span
                        style={{
                          color:
                            ob.status === 'PROVED_TRUE'
                              ? 'var(--viz-ok)'
                              : ob.status === 'DOMAIN_EMPTY' || ob.status === 'PROVED_FALSE'
                                ? 'var(--viz-err)'
                                : 'var(--accent)',
                        }}
                      >
                        {ob.status ? `[${ob.status}] ` : ''}
                        {ob.result}
                      </span>
                    </div>
                  ))}
                </div>
              )}

              <ul className="space-y-1 text-[12.5px] text-[var(--text-secondary)]">
                {(mathOutput.certificate.proof_steps ?? []).map((st: string, i: number) => (
                  <li key={i} className="font-mono">
                    • {st}
                  </li>
                ))}
              </ul>
            </section>
          )}
        </div>
      )}

      {tab === 'library' && (
        <div className="space-y-5">
          <section
            className="rounded-[var(--radius-lg)] p-5 space-y-4"
            style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)' }}
          >
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-[16px] font-medium text-[var(--text-primary)]">
                  Wake-Sleep 持久概念记忆库 (.rinko_science_library.json)
                </h2>
                <p className="text-[12.5px] text-[var(--text-muted)]">
                  仅当抽象概念满足 NetGain(c) &gt; 0 且跨至少 2 个不同任务复用时才准入库。
                </p>
              </div>
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  disabled={busy}
                  onClick={consolidateLibrary}
                  className="inline-flex items-center gap-1.5 rounded-[var(--radius-sm)] px-3 py-1.5 text-[12.5px] font-medium text-white"
                  style={{ backgroundColor: 'var(--accent)' }}
                >
                  <Sparkles size={13.5} />
                  Wake-Sleep 抽象整理
                </button>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => runTheorize('blind_transfer')}
                  className="inline-flex items-center gap-1.5 rounded-[var(--radius-sm)] px-3 py-1.5 text-[12.5px] hover:bg-[var(--bg-hover)]"
                  style={{ border: '1px solid var(--border-subtle)' }}
                >
                  <BookMarked size={13.5} className="text-[var(--accent)]" />
                  运行跨领域盲测审计
                </button>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => runTheorize('evolution_eval')}
                  className="inline-flex items-center gap-1.5 rounded-[var(--radius-sm)] px-3 py-1.5 text-[12.5px] hover:bg-[var(--bg-hover)]"
                  style={{ border: '1px solid var(--border-subtle)' }}
                >
                  <Activity size={13.5} className="text-[var(--viz-ok)]" />
                  纵向智能演化评测
                </button>
                <button
                  type="button"
                  onClick={exportLibrary}
                  className="inline-flex items-center gap-1.5 rounded-[var(--radius-sm)] px-3 py-1.5 text-[12.5px] hover:bg-[var(--bg-hover)]"
                  style={{ border: '1px solid var(--border-subtle)' }}
                >
                  导出 JSON
                </button>
                <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-[var(--radius-sm)] px-3 py-1.5 text-[12.5px] hover:bg-[var(--bg-hover)]" style={{ border: '1px solid var(--border-subtle)' }}>
                  <Upload size={13.5} />
                  导入
                  <input type="file" accept=".json" onChange={handleImportLib} className="hidden" />
                </label>
                <button
                  type="button"
                  onClick={resetLibrary}
                  className="inline-flex items-center gap-1.5 rounded-[var(--radius-sm)] px-3 py-1.5 text-[12.5px] hover:bg-[var(--bg-hover)]"
                  style={{ border: '1px solid var(--border-subtle)' }}
                >
                  <Trash2 size={13.5} />
                  清空
                </button>
              </div>
            </div>

            <div className="grid gap-4 sm:grid-cols-2">
              <div className="space-y-2">
                <div className="text-[12.5px] font-medium text-[var(--text-secondary)]">
                  已准入概念 ({libraryState?.concepts?.length ?? 0})
                </div>
                {(libraryState?.concepts ?? []).length === 0 ? (
                  <p className="text-[12.5px] text-[var(--text-muted)]">暂无已准入概念。在物理发现面板运行至少 2 条共享子结构的公式后点击整理。</p>
                ) : (
                  (libraryState?.concepts ?? []).map((c: any) => (
                    <div
                      key={c.name}
                      className="rounded-[var(--radius-sm)] p-2.5 font-mono text-[12px]"
                      style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)' }}
                    >
                      <div className="text-[var(--text-primary)]">
                        {c.name}(arity={c.arity}) = {c.formula}
                      </div>
                      <div className="text-[var(--viz-ok)]">
                        NetGain: +{c.net_gain_bits} bits · 来源: {c.source_tasks?.join(', ')}
                      </div>
                    </div>
                  ))
                )}
              </div>

              <div className="space-y-2">
                <div className="text-[12.5px] font-medium text-[var(--text-secondary)]">
                  演绎定理 ({libraryState?.verified_theorems?.length ?? 0}) · OOD 验证定律 ({libraryState?.validated_laws?.length ?? 0}) · 待验证隔离区 ({libraryState?.pending_verification?.length ?? 0}) · 沙盒猜想 ({libraryState?.ephemeral_conjectures?.length ?? 0})
                </div>
                {[...(libraryState?.verified_theorems ?? []), ...(libraryState?.validated_laws ?? [])].slice(-6).map((th: any, i: number) => (
                  <div
                    key={i}
                    className="flex items-center justify-between rounded-[var(--radius-sm)] px-3 py-2 font-mono text-[12px]"
                    style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)' }}
                  >
                    <span className="truncate">{th.task}: {th.formula}</span>
                    <span className="text-[var(--text-muted)]">{th.dl}b</span>
                  </div>
                ))}
              </div>
            </div>
          </section>

          {transferOutput && (
            <section
              className="rounded-[var(--radius-lg)] p-5 space-y-3"
              style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)' }}
            >
              <div className="flex items-center justify-between">
                <div className="text-[15px] font-medium text-[var(--text-primary)]">
                  零泄漏全成本盲测迁移审计 (含三重负对照)
                </div>
                <span
                  className="rounded-full px-3 py-1 font-mono text-[12px]"
                  style={{
                    backgroundColor: 'var(--bg-active)',
                    color: transferOutput.verdict === 'PASS' ? 'var(--viz-ok)' : transferOutput.verdict === 'INVALID' ? 'var(--viz-err)' : 'var(--accent)',
                  }}
                >
                  裁决: {transferOutput.verdict}
                </span>
              </div>
              <div className="grid gap-3 sm:grid-cols-4 font-mono text-[12.5px]">
                <div className="rounded-[var(--radius-sm)] p-3" style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)' }}>
                  <div className="text-[var(--text-muted)]">源域全流程实测成本</div>
                  <div>{transferOutput.ledger?.source_total_cost}</div>
                </div>
                <div className="rounded-[var(--radius-sm)] p-3" style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)' }}>
                  <div className="text-[var(--text-muted)]">目标域解出数与计算压缩比</div>
                  <div>
                    {transferOutput.baseline?.solved}/{transferOutput.baseline?.total} → {transferOutput.transfer?.solved}/{transferOutput.transfer?.total}{' '}
                    ({transferOutput.unified_ledger?.raw_resources?.target_eval_compression_ratio ?? '—'}x)
                  </div>
                </div>
                <div className="rounded-[var(--radius-sm)] p-3" style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)' }}>
                  <div className="text-[var(--text-muted)]">净收益 (均衡 / 纯算力零罚分)</div>
                  <div>
                    {transferOutput.unified_ledger?.pricing_schedules?.balanced_scientific?.net_savings ?? transferOutput.ledger?.net_savings} /{' '}
                    {transferOutput.unified_ledger?.pricing_schedules?.compute_dominant?.net_savings ?? '—'} (K*={transferOutput.ledger?.break_even_horizon_k ?? '∞'})
                  </div>
                </div>
                <div className="rounded-[var(--radius-sm)] p-3" style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)' }}>
                  <div className="text-[var(--text-muted)]">四重负对照 (乱序/随机/陌生域/OOD崩溃)</div>
                  <div className="text-[var(--viz-ok)]">
                    {transferOutput.controls?.shuffled_y?.passed ? '✓' : '✗'} / {transferOutput.controls?.random_concepts?.passed ? '✓' : '✗'} / {transferOutput.controls?.alien_full_solve?.passed ? '✓' : '✗'} / {transferOutput.controls?.ood_regime_breakdown?.passed ? '✓' : '✗'}
                  </div>
                </div>
              </div>
              {transferOutput.reproducibility_digest && (
                <div className="font-mono text-[11.5px] text-[var(--text-muted)]">
                  跨进程确定性指纹: {transferOutput.reproducibility_digest}
                </div>
              )}
            </section>
          )}

          {evolutionOutput && (
            <section
              className="rounded-[var(--radius-lg)] p-5 space-y-3"
              style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)' }}
            >
              <div className="flex items-center justify-between">
                <div className="text-[15px] font-medium text-[var(--text-primary)]">
                  纵向持续创造能力与防伪演化评测
                </div>
                <span className="font-mono text-[12px] text-[var(--viz-ok)]">
                  误入库率: {evolutionOutput.metrics?.false_knowledge_admission_rate} · 跨族复合率: {evolutionOutput.metrics?.cross_family_composition_rate}
                </span>
              </div>
              <div className="grid gap-3 sm:grid-cols-3 font-mono text-[12.5px]">
                <div className="rounded-[var(--radius-sm)] p-3" style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)' }}>
                  <div className="text-[var(--text-muted)]">首次陌生结构均耗</div>
                  <div>{evolutionOutput.metrics?.first_encounter_novel_cost}</div>
                </div>
                <div className="rounded-[var(--radius-sm)] p-3" style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)' }}>
                  <div className="text-[var(--text-muted)]">累计复用净收益</div>
                  <div>{evolutionOutput.metrics?.cumulative_reuse_net_gain}</div>
                </div>
                <div className="rounded-[var(--radius-sm)] p-3" style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)' }}>
                  <div className="text-[var(--text-muted)]">同族适应成本比</div>
                  <div>{evolutionOutput.metrics?.within_family_adaptation_ratio}</div>
                </div>
              </div>
            </section>
          )}
        </div>
      )}
    </div>
  );
};
