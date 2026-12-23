import React, { useEffect, useRef } from 'react';
import { ArrowUpRight, ChevronDown, Loader2, RefreshCw, SquarePen } from 'lucide-react';
import { useWorkspace } from '../../context/WorkspaceContext';
import type { ResearchReply } from '../../context/useResearchThread';
import { RinkoEmblem } from '../emblem/RinkoEmblem';
import { useTheme } from '../../context/ThemeContext';

const labels: Record<string, string> = {
  paired: '同式逐步核验', stress: '压力测试与回滚', experiment: '区分实验', repair_projection: '修复离散式', phases_ms: '各阶段耗时 (ms)', cpu_ms: '进程 CPU (ms)',
  projection: '递推实验', forecast: '原公式推演', alternative: '重构模型推演', continuous: '连续模型',
  plan: '研究计划', checks: '完成核验', interpretation: '语义与参数', comparison: '隔离回测', lineage: '版本来源',
  trace: '研究记录', diagnostics: '数值诊断', prospective_validation: '新实测核验', failures: '未完成项',
  columns: '列名', models: '候选与验证', summary: '数据摘要', invariant: '低漂移关系', mode: '研究方向', goal: '研究问题', layout: '数据布局', interval: '时间间隔', baseline: '对照', time: '时间列',
  elapsed_ms: '用时 (ms)', queries: '观测次数', candidates: '候选数', confidence: '意图模型分数',
  holdout: '留出观测', variables: '变量与单位', obligations: '证明义务', precondition: '适用条件',
  programs: '可执行结构', rules: '已学组合', exact_check: '精确数列检查', independent_conjecture: '独立猜想',
  formula: '公式', observations: '观测', prediction: '预测', verification: '核验',
  counterexample: '反例', tool: '工具', proposals: '候选', sequence: '数列',
  physics: '物理实验', memory: '工具记忆', kind: '任务', evidence: '证据',
  tools: '工具', status: '状态', method: '方法', cost: '成本', model: '模型',
};

function display(value: unknown) {
  if (value == null) return '—';
  if (typeof value === 'boolean') return value ? '是' : '否';
  return typeof value === 'object' ? JSON.stringify(value, null, 2) : String(value);
}

type PathResult = { source: string; columns: string[]; times: number[]; rows: number[][] };

function Projection({ reply }: { reply: ResearchReply }) {
  const data = reply.evidence?.forecast as PathResult | undefined;
  const other = reply.evidence?.alternative as PathResult | undefined;
  const repaired = reply.evidence?.repair_projection as PathResult | undefined;
  if (!data?.rows?.length) return null;
  return (
    <details className="mt-3 text-[13px]">
      <summary className="cursor-pointer font-medium text-[var(--accent)]">预测表 · {data.rows.length} 步{other ? ' · 含连续候选' : ''}{repaired ? ' · 含修复版' : ''}</summary>
      <div className="mt-2 max-h-80 overflow-auto rounded-lg border border-[var(--border-subtle)]">
        <table className="w-full whitespace-nowrap text-right font-mono text-xs" aria-label="联合递推结果">
          <thead className="sticky top-0 bg-[var(--bg-surface)]"><tr>
            <th className="p-2">时间</th>
            {data.columns.map(k => <th className="p-2" key={k}>{k} · {data.source === 'continuous' ? '重构' : data.source === 'repaired' ? '修复' : '原式'}</th>)}
            {other?.columns.map(k => <th className="p-2" key={'alt-' + k}>{k} · 重构</th>)}
            {repaired?.columns.map(k => <th className="p-2" key={'repair-' + k}>{k} · 修复</th>)}
          </tr></thead>
          <tbody>{data.rows.map((row, i) => <tr className="border-t border-[var(--border-subtle)]" key={i}>
            <td className="p-2">{Number(data.times[i].toPrecision(10))}</td>
            {row.map((n, j) => <td className="p-2" key={j}>{Number(n.toPrecision(10))}</td>)}
            {other?.columns.map((k, j) => <td className="p-2" key={'alt-' + k}>{other.rows[i] ? Number(other.rows[i][j].toPrecision(10)) : '—'}</td>)}
            {repaired?.columns.map((k, j) => <td className="p-2" key={'repair-' + k}>{repaired.rows[i] ? Number(repaired.rows[i][j].toPrecision(10)) : '—'}</td>)}
          </tr>)}</tbody>
        </table>
      </div>
    </details>
  );
}

type PairedData = {
  times: number[]; columns: string[]; actual: number[][];
  single: { rows: number[][] }; free: { rows: number[][] };
};

function Paired({ reply }: { reply: ResearchReply }) {
  const scored = reply.evidence?.prospective_validation as { paired?: PairedData } | undefined;
  const data = (scored?.paired ?? reply.evidence?.paired) as PairedData | undefined;
  if (!data?.actual?.length) return null;
  const paths = [data.actual, data.single.rows, data.free.rows];
  return (
    <details className="mt-3 text-[13px]">
      <summary className="cursor-pointer font-medium text-[var(--accent)]">
        同一公式逐步核验 · {scored ? '新实测' : '历史留出'} {data.times.length} 步
      </summary>
      <div className="mt-2 max-h-80 overflow-auto rounded-lg border border-[var(--border-subtle)]">
        <table className="w-full whitespace-nowrap text-right font-mono text-xs" aria-label="单步与自由递推核验">
          <thead className="sticky top-0 bg-[var(--bg-surface)]"><tr>
            <th className="p-2">时间</th>
            {['实测','单步','自由递推'].flatMap(label => data.columns.map(k =>
              <th key={label+k} className="p-2">{k} · {label}</th>))}
          </tr></thead>
          <tbody>{data.times.map((t,i) => <tr key={i} className="border-t border-[var(--border-subtle)]">
            <td className="p-2">{Number(t.toPrecision(10))}</td>
            {paths.flatMap((path,j) => data.columns.map((k,m) =>
              <td className="p-2" key={j+'-'+k}>{path[i] ? Number(path[i][m].toPrecision(10)) : '—'}</td>))}
          </tr>)}</tbody>
        </table>
      </div>
    </details>
  );
}

const Evidence: React.FC<{ reply: ResearchReply }> = ({ reply }) => {
  const fields = Object.entries({ ...reply.evidence, ...reply.metrics });
  const steps = Array.isArray(reply.steps) ? reply.steps : [];
  if (!fields.length && !steps.length) return null;
  return (
    <details className="group mt-2.5 text-[12.5px] text-[var(--text-secondary)]">
      <summary className="flex w-fit cursor-pointer list-none items-center gap-1.5 hover:text-[var(--accent)]">
        <ChevronDown size={14} className="transition-transform group-open:rotate-180" />
        过程与证据
        {reply.metrics?.elapsed_ms != null && <span className="ml-1 font-mono text-xs text-[var(--text-muted)]">后端 {display(reply.metrics.elapsed_ms)} ms</span>}
      </summary>
      <div className="mt-2 space-y-3 rounded-[var(--radius-md)] border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-4 py-3">
        {steps.length > 0 && (
          <ol className="list-decimal space-y-1 pl-4 marker:text-[var(--accent)]">
            {steps.map((step, index) => <li key={index}>{display(step)}</li>)}
          </ol>
        )}
        <dl className="space-y-2">
          {fields.map(([key, value]) => (
            <div key={key} className="grid grid-cols-1 gap-1 sm:grid-cols-[130px_1fr] sm:gap-3">
              <dt className="text-[var(--text-muted)]">{labels[key] ?? key}</dt>
              <dd className="max-h-60 min-w-0 overflow-y-auto whitespace-pre-wrap font-mono text-xs leading-relaxed text-[var(--text-primary)]">{display(value)}</dd>
            </div>
          ))}
        </dl>
      </div>
    </details>
  );
};

export const ResearchThread: React.FC = () => {
  const { research, busy } = useWorkspace();
  const { prefs, effectiveTheme, effectiveMode, effectiveReducedMotion } = useTheme();
  const { turns, pending, send, reset } = research;
  const latest = useRef<HTMLDivElement>(null);
  useEffect(() => {
    latest.current?.scrollIntoView({ block: 'start' });
  }, [turns]);

  return (
    <section className="flex min-h-0 w-full max-w-[760px] flex-1 flex-col" aria-label="本地研究对话">
      <header className="flex shrink-0 items-center justify-between gap-3 border-b border-[var(--border-subtle)] pb-2">
        <div className="flex items-center gap-2">
          <RinkoEmblem size={44} compact theme={effectiveTheme} mode={effectiveMode} state={pending ? 'computing' : 'idle'} quality={prefs.emblemQuality} reducedMotion={effectiveReducedMotion} />
          <div>
            <h1 className="text-[15px] font-medium">凛子 Rinko</h1>
            <p className="text-xs text-[var(--text-muted)]">本地研究 · 最近四轮对话与关联的研究记录</p>
          </div>
        </div>
        <button type="button" title="清空本页对话，保留已学工具" onClick={reset} className="flex items-center gap-1.5 rounded-lg px-2.5 py-2 text-[13px] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]">
          <SquarePen size={14}/> 新对话
        </button>
      </header>
      <div role="log" aria-label="提问与研究结果" className="min-h-0 flex-1 space-y-7 overflow-y-auto overscroll-contain px-1 py-5 [overflow-wrap:anywhere]">
        {turns.map(({ question, reply, error }, index) => (
          <div key={index} ref={index === turns.length - 1 ? latest : undefined} className="scroll-mt-4">
            <p className="ml-auto w-fit max-w-[90%] whitespace-pre-wrap rounded-2xl rounded-tr-sm bg-[var(--bg-active)] px-4 py-2.5 text-[14px]">{question.length > 1600 ? question.slice(0, 320) + '…（已发送 ' + question.length.toLocaleString() + ' 字符）' : question}</p>
            <div className="mt-4 flex items-center gap-2 text-xs font-medium text-[var(--accent)]">
              <span className="h-2 w-2 rotate-45 rounded-[2px] bg-current" />
              凛子 {reply?.kind && <span className="text-[var(--text-muted)]">· {labels[reply.kind] ?? reply.kind}</span>}
            </div>
            {reply ? (
              <div className="mt-2">
                <p className="whitespace-pre-wrap text-[15px] leading-[1.85]">{reply.answer}</p>
                <Projection reply={reply} />
                <Paired reply={reply} />
                <Evidence reply={reply} />
              </div>
            ) : error ? (
              <div className="mt-2 flex flex-wrap items-center gap-3 text-[13px] text-[var(--viz-err)]">
                <span role="alert">{error}</span>
                {index === turns.length - 1 && (
                  <button type="button" onClick={() => send(question)} disabled={busy || !!research.draft} className="inline-flex items-center gap-1 text-[var(--accent)] hover:underline">
                    <RefreshCw size={12}/> 重试
                  </button>
                )}
              </div>
            ) : (
              <div className="mt-2 flex items-center gap-2 text-sm text-[var(--text-secondary)]">
                <Loader2 size={15} className="animate-spin" /> 正在本地计算…
              </div>
            )}
          </div>
        ))}
      </div>
    </section>
  );
};

const examples = [
  ['从观测找公式', '研究这些观测 (0,1) (1,4) (2,9) (3,16) (4,25) (5,36)'],
  ['研究单摆', '研究单摆周期与摆长的关系'],
  ['推断数列', '寻找数列 1,4,9,16,25,36 的规律'],
  ['查看工具', '你学会了哪些工具？'],
];

export const Examples: React.FC<{ fill: (value: string) => void }> = ({ fill }) => {
  const { research } = useWorkspace();
  const last = research.turns.at(-1)?.reply;
  const options = !last ? examples : [
    ...(last.evidence?.formula ? [['代入 x = 8', '刚才的公式在 x=8 时是多少？']] : []),
    examples[0], examples[3],
  ];
  return (
    <div className="flex flex-wrap items-center justify-center gap-x-3 gap-y-1 py-2 text-xs text-[var(--text-secondary)]">
      {options.map(([title, message]) => (
        <button key={title} type="button" onClick={() => fill(message)} title={message}
          className="inline-flex items-center gap-1 rounded-md py-1 hover:text-[var(--accent)]">
          {title} <ArrowUpRight size={12} className="text-[var(--accent)]"/>
        </button>
      ))}
    </div>
  );
};
