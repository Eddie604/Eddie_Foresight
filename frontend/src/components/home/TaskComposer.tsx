import { Examples } from './ResearchThread';
import React, { useMemo, useRef, useState } from 'react';
import { ArrowUp, Cpu, FileUp, FlaskConical, Info, Loader2, RefreshCw } from 'lucide-react';
import { useWorkspace } from '../../context/WorkspaceContext';
import type { ModelId, TaskId } from '../../types/rinko';

interface SlashCmd {
  cmd: string;
  desc: string;
  example: string;
}

const SLASH_COMMANDS: SlashCmd[] = [
  { cmd: '/run', desc: '按当前或指定引擎、任务、种子运行实验', example: '/run tri boundary 727' },
  { cmd: '/continue', desc: '在当前会话中连续运行多轮学习', example: '/continue 3' },
  { cmd: '/science', desc: '打开物理与数学自主发现引擎 (Rinko v3)', example: '/science' },
  { cmd: '/inspect', desc: '打开右侧技术检查器与参数面板', example: '/inspect' },
  { cmd: '/report', desc: '阅读 Foresight 自主认知闭环研究报告', example: '/report' },
  { cmd: '/review', desc: '打开原始 Triad 跨任务费用复核页', example: '/review' },
  { cmd: '/reset', desc: '清空当前会话记忆并重置状态', example: '/reset' },
];

const MODEL_IDS: ModelId[] = ['tri', 'probe', 'court', 'kernel', 'rules', 'transplant'];
const TASK_IDS: TaskId[] = ['boundary', 'switch', 'pair'];

export const TaskComposer: React.FC = () => {
  const {
    research,
    setErrorMsg,
    meta,
    config,
    setConfig,
    randomizeSeed,
    runExperiment,
    setEmblemState,
    busy,
    setPage,
    setInspectorOpen,
    resetSession,
    importRunsJson,
    canContinueSession,
    sessionRuns,
    errorMsg,
  } = useWorkspace();

  const { draft: text, setDraft: setText, pending } = research;
  const chatting = research.turns.length > 0;
  const locked = busy || pending;
  const [focused, setFocused] = useState(false);
  const [feedback, setFeedback] = useState<{
    kind: 'info' | 'error';
    text: string;
  } | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const showSlashMenu = useMemo(() => {
    const t = text.trimStart();
    return t.startsWith('/') && !t.includes(' ');
  }, [text]);

  const filteredCommands = useMemo(() => {
    const q = text.trim().toLowerCase();
    return SLASH_COMMANDS.filter((c) => c.cmd.startsWith(q));
  }, [text]);

  const autoResize = (el: HTMLTextAreaElement) => {
    el.style.height = 'auto';
    el.style.height = `${Math.min(Math.max(el.scrollHeight, 56), 190)}px`;
  };

  const parseStructuredInput = (raw: string) => {
    const tokens = raw.trim().split(/\s+/).filter(Boolean);
    let model: ModelId | undefined;
    let task: TaskId | undefined;
    let seed: number | undefined;
    let rounds = 1;
    let path: number | undefined;
    let generation: number | undefined;
    let command: string | null = null;
    let unrecognized = false;

    for (const tok of tokens) {
      const low = tok.toLowerCase();
      if (low.startsWith('/') && tok === tokens[0]) {
        command = low;
        continue;
      }
      if ((MODEL_IDS as string[]).includes(low)) {
        model = low as ModelId;
        continue;
      }
      if ((TASK_IDS as string[]).includes(low)) {
        task = low as TaskId;
        continue;
      }
      if (low === '边界判断') {
        task = 'boundary';
        continue;
      }
      if (low === '条件切换') {
        task = 'switch';
        continue;
      }
      if (low === '三值组合') {
        task = 'pair';
        continue;
      }
      const mSeed = low.match(/^(?:seed=)?(\d{1,10})$/);
      if (mSeed) {
        const val = Number(mSeed[1]);
        if (command === '/continue' && val >= 1 && val <= 8 && rounds === 1) {
          rounds = val;
        } else if (val >= 0 && val < 2147483648) {
          seed = val;
        }
        continue;
      }
      const mRounds = low.match(/^rounds?=(\d+)$/);
      if (mRounds) {
        rounds = Math.max(1, Math.min(8, Number(mRounds[1])));
        continue;
      }
      const mPath = low.match(/^path=([0-2])$/);
      if (mPath) {
        path = Number(mPath[1]);
        continue;
      }
      const mGen = low.match(/^gen(?:eration)?=(\d{1,2})$/);
      if (mGen && Number(mGen[1]) <= 16) {
        generation = Number(mGen[1]);
        continue;
      }
      unrecognized = true;
    }
    return { unrecognized, command, model, task, seed, rounds, path, generation };
  };

  const structured = useMemo(() => parseStructuredInput(text.length > 2048 ? "research" : text.trim()), [text]);
  const numericPrompt = /^\d+(?:\s+\d+)+$/.test(text.trim()) || (chatting && /^\d+$/.test(text.trim()));
  const isRun = !numericPrompt && !structured.unrecognized && !structured.command &&
    (structured.model !== undefined || structured.task !== undefined ||
      structured.seed !== undefined || structured.path !== undefined ||
      structured.generation !== undefined);
  const ask = !!text.trim() && !structured.command && !isRun;
  const researchMode = ask || (chatting && !text.trim());
  const dataPicker = (
    <label className="inline-flex h-7 cursor-pointer items-center gap-1.5 rounded-lg px-2 text-[12.5px] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]"
      title="把 CSV、TSV、TXT、Markdown 或 JSON 追加到输入框，确认后一起发送">
      <FileUp size={13.5} /> 添加数据
      <input type="file" className="hidden" accept=".csv,.tsv,.txt,.md,.json" disabled={locked}
        onChange={async (e) => {
          const file = e.target.files?.[0];
          e.target.value = '';
          if (!file) return;
          try {
            if (file.size > 8_000_000) throw new Error('文件过大，请分批分析。');
            const data = new TextDecoder('utf-8', { fatal: true }).decode(await file.arrayBuffer());
            const next = [textareaRef.current?.value, data].filter(Boolean).join('\n');
            if (next.length > 2_000_000) throw new Error('问题和观测合计超过 200 万字符，请分批分析。');
            setText(next);
            setFeedback(null);
            requestAnimationFrame(() => { if (textareaRef.current) autoResize(textareaRef.current); });
          } catch (err) {
            setFeedback({kind:'error',text:err instanceof TypeError ? '请使用 UTF-8 文本文件。' : String(err)});
          }
        }} />
    </label>
  );

  const handleSubmit = async () => {
    if (locked) return;
    setErrorMsg(null);
    setFeedback(null);
    const trimmed = text.trim();

    if (!trimmed) {
      if (chatting) return;
      await runExperiment({ navigateToLab: true });
      return;
    }

    if (trimmed.length > 2_000_000) {
      setFeedback({ kind: 'error', text: '问题和观测合计超过 200 万字符，未发送。请分批分析。' });
      return;
    }
    if (ask) {
      void research.send(trimmed);
      if (textareaRef.current) textareaRef.current.style.height = '56px';
      return;
    }
    const parsed = structured;

    if (parsed.command === '/science') {
      setPage('science');
      setText('');
      return;
    }
    if (parsed.command === '/inspect') {
      setInspectorOpen(true);
      setText('');
      return;
    }
    if (parsed.command === '/report') {
      setPage('research');
      setText('');
      return;
    }
    if (parsed.command === '/review') {
      window.open('/review', '_blank', 'noopener,noreferrer');
      setText('');
      return;
    }
    if (parsed.command === '/reset') {
      resetSession();
      research.reset();
      setText('');
      setFeedback({ kind: 'info', text: '已清空本页对话并重置实验会话，保留已学工具。' });
      return;
    }

    if (parsed.command === '/run' || parsed.command === '/continue' || isRun) {
      await runExperiment({
        model: parsed.model ?? config.model,
        task: parsed.task ?? config.task,
        seed: parsed.seed ?? config.seed,
        path: parsed.path ?? config.path,
        generation: parsed.generation ?? config.generation,
        rounds: parsed.rounds,
        navigateToLab: true,
      });
      return;
    }

    setFeedback({ kind: 'error', text: '指令未识别。输入 / 查看可用指令。' });
  };

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    const content = await file.text();
    const res = importRunsJson(content);
    if (res.error) {
      setFeedback({ kind: 'error', text: res.error });
    } else {
      setFeedback({
        kind: 'info',
        text: `已导入 ${res.imported} 条历史运行记录用于本地可视化复查（注：导出 JSON 不等于可恢复训练状态）。`,
      });
    }
  };

  return (
    <div className="relative w-full max-w-[760px] shrink-0">
      {/* Slash Command Floating Menu */}
      {showSlashMenu && filteredCommands.length > 0 && (
        <div
          className="absolute bottom-full left-0 mb-2 w-full max-w-[460px] overflow-hidden rounded-[var(--radius-md)] p-1.5 z-30"
          style={{
            backgroundColor: 'var(--bg-surface)',
            border: '1px solid var(--border-strong)',
            boxShadow: 'var(--shadow-popover)',
          }}
        >
          <div className="px-2.5 py-1 text-[11px] font-medium text-[var(--text-muted)]">
            可用结构化指令
          </div>
          {filteredCommands.map((item) => (
            <button
              key={item.cmd}
              type="button"
              onClick={() => {
                setText(`${item.example} `);
                textareaRef.current?.focus();
              }}
              className="flex w-full items-center justify-between rounded-[var(--radius-sm)] px-2.5 py-1.5 text-left transition-colors hover:bg-[var(--bg-hover)]"
            >
              <span className="flex items-center gap-2">
                <span className="font-mono text-[12.5px] font-medium text-[var(--accent)]">
                  {item.cmd}
                </span>
                <span className="text-[12.5px] text-[var(--text-secondary)]">
                  {item.desc}
                </span>
              </span>
              <span className="font-mono text-[11px] text-[var(--text-muted)]">
                {item.example}
              </span>
            </button>
          ))}
        </div>
      )}

      {/* Main Composer Vessel */}
      <div
        className="relative flex flex-col justify-between transition-all"
        style={{
          minHeight: '124px',
          borderRadius: 'var(--radius-composer)',
          backgroundColor: 'var(--bg-surface)',
          border: `1px solid ${focused ? 'var(--accent)' : 'var(--border-subtle)'}`,
          boxShadow: focused
            ? `0 0 0 3px var(--bg-active), var(--shadow-composer)`
            : 'var(--shadow-composer)',
          transitionDuration: 'var(--dur-hover)',
        }}
      >
        <div className="px-5 pt-4 pb-2">
          <textarea
            ref={textareaRef}
            rows={2}
            value={text}
            onFocus={() => {
              setFocused(true);
              if (!locked) setEmblemState('input');
            }}
            onBlur={() => {
              setFocused(false);
              if (!locked) setEmblemState(sessionRuns.length > 0 ? 'waiting' : 'idle');
            }}
            onChange={(e) => {
              setText(e.target.value);
              autoResize(e.target);
            }}
            onKeyDown={(e) => {
              if (e.nativeEvent.isComposing || e.keyCode === 229) return;
              if (e.key === 'Enter' && (e.ctrlKey || e.metaKey || !e.shiftKey)) {
                e.preventDefault();
                handleSubmit();
              }
            }}
            aria-label="向凛子提问或输入实验指令"
            placeholder={chatting ? '继续追问，或输入新观测…' : '描述研究问题，粘贴观测或添加数据文件…'}
            className="w-full resize-none bg-transparent text-[15px] leading-relaxed text-[var(--text-primary)] placeholder:text-[var(--text-muted)] outline-none"
          />
        </div>

        {/* Bottom Toolbar — Quiet borderless ghost controls + right-pinned Run button */}
        <div className="flex items-center justify-between gap-2 px-3.5 pb-3 pt-1">
          {researchMode ? (
            <div className="flex items-center gap-1">
              {dataPicker}
              <span className="text-xs text-[var(--text-muted)]">
                本地研究 {text.length > 500 && ' · ' + text.length.toLocaleString() + ' 字符'}
              </span>
            </div>
          ) : (
            <div className="flex min-w-0 flex-wrap items-center gap-0.5 sm:gap-1">
              {dataPicker}
              <input
                ref={fileInputRef}
                type="file"
                accept=".json,application/json"
                onChange={handleFileChange}
                className="hidden"
              />
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                title="导入已导出的 rinko-runs.json 记录，仅作复查"
                className="inline-flex h-7 items-center gap-1.5 rounded-lg px-2 text-[12.5px] text-[var(--text-secondary)] transition-colors hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
              >
                <FileUp size={13.5} />
                <span className="hidden sm:inline">导入记录</span>
              </button>

              <span className="h-3.5 w-px bg-[var(--border-subtle)]" aria-hidden="true" />

              {/* Task Ghost Selector */}
              <label className="inline-flex h-7 items-center gap-1 rounded-lg px-2 text-[12.5px] text-[var(--text-secondary)] transition-colors hover:bg-[var(--bg-hover)] cursor-pointer">
                <FlaskConical size={13} className="shrink-0 text-[var(--text-muted)]" />
                <select
                  aria-label="模拟任务"
                  value={config.task}
                  onChange={(e) => setConfig({ task: e.target.value as TaskId })}
                  className="bg-transparent text-[12.5px] text-[var(--text-primary)] outline-none cursor-pointer"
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

              <span className="h-3.5 w-px bg-[var(--border-subtle)]" aria-hidden="true" />

              {/* Engine Ghost Selector */}
              <label className="inline-flex h-7 items-center gap-1 rounded-lg px-2 text-[12.5px] text-[var(--text-secondary)] transition-colors hover:bg-[var(--bg-hover)] cursor-pointer">
                <Cpu size={13} className="shrink-0 text-[var(--text-muted)]" />
                <select
                  aria-label="计算引擎"
                  value={config.model}
                  onChange={(e) => setConfig({ model: e.target.value as ModelId })}
                  className="bg-transparent text-[12.5px] text-[var(--text-primary)] outline-none cursor-pointer max-w-[130px] sm:max-w-none"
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
            </div>
          )}
          <div className="ml-auto flex shrink-0 items-center gap-2">
            {!researchMode && (
              <button
                type="button"
                onClick={randomizeSeed}
                title="点击随机切换实验种子"
                className="hidden sm:inline-flex h-7 items-center gap-1 rounded-lg px-2 font-mono text-[11.5px] tabular-nums text-[var(--text-muted)] transition-colors hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
              >
                <RefreshCw size={11} />
                <span>
                  {canContinueSession
                    ? `第 ${(sessionRuns.at(-1)?.round ?? 0) + 1} 轮`
                    : `#${config.seed}`}
                </span>
              </button>
            )}
            <button
              type="button"
              disabled={locked || (chatting && !text.trim())}
              onClick={handleSubmit}
              aria-label={researchMode ? '发送问题' : '运行实验'}
              className="inline-flex h-8 items-center gap-1.5 rounded-full px-3.5 text-[13px] font-medium transition-transform active:scale-95"
              style={{
                backgroundColor: 'var(--accent)',
                color: 'var(--accent-fg)',
              }}
            >
              {locked ? (
                <Loader2 size={14} className="animate-spin" />
              ) : (
                <ArrowUp size={14} strokeWidth={2.1} />
              )}
              <span>{locked ? '推理中' : researchMode ? '发送' : '运行'}</span>
            </button>
          </div>
        </div>
      </div>

      {!locked && !text && (
        <Examples fill={(message) => {
          setText(message);
          requestAnimationFrame(() => {
            const el = textareaRef.current;
            if (el) {
              el.focus();
              autoResize(el);
            }
          });
        }} />
      )}

      {(feedback || errorMsg) && (
        <div
          role="status"
          className="mt-3 flex items-start justify-between gap-3 pl-3 text-[13px]"
          style={{
            borderLeft: `2px solid ${
              feedback?.kind === 'error' || errorMsg ? 'var(--viz-err)' : 'var(--accent)'
            }`,
            color:
              feedback?.kind === 'error' || errorMsg
                ? 'var(--viz-err)'
                : 'var(--text-secondary)',
          }}
        >
          <div className="flex items-start gap-2 leading-relaxed">
            <Info size={15} className="mt-0.5 shrink-0" />
            <span>{errorMsg || feedback?.text}</span>
          </div>
        </div>
      )}
    </div>
  );
};
