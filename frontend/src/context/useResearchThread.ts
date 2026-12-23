import { useRef, useState } from 'react';

export type ResearchReply = {
  answer: string;
  research_id?: string;
  kind: string;
  evidence?: Record<string, unknown>;
  steps?: string[];
  metrics?: Record<string, unknown>;
};

export type Turn = {
  question: string;
  reply?: ResearchReply;
  error?: string;
};

// Display turns are ephemeral. Server-owned research objects travel by opaque reference.
export function useResearchThread() {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [draft, setDraft] = useState('');
  const active = useRef<AbortController | null>(null);
  const last = turns.at(-1);
  const pending = !!last && !last.reply && !last.error;

  async function send(message: string) {
    if (active.current || !message.trim()) return;
    const controller = new AbortController();
    active.current = controller;
    const previous = turns.filter(t => t.reply).slice(-4);
    const history = previous.flatMap(({ question, reply }) => [
      { role: 'user', text: question.slice(0, 1200) },
      { role: 'assistant', text: reply!.answer.slice(0, 1600), research_id: reply!.research_id },
    ]);
    const update = (result: Partial<Turn>) => {
      if (active.current !== controller) return;
      setTurns(current => [...current.slice(0, -1), { question: message, ...result }]);
    };

    setDraft('');
    setTurns(current => [...current, { question: message }]);
    const timer = window.setTimeout(() => controller.abort(), 120000);
    try {
      const response = await fetch('/api/cognition', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message, history }),
        signal: controller.signal,
      });
      if (response.status === 413) throw new Error('观测数据超出接口容量，未截断数据。请分批分析。');
      const data = await response.json().catch(() => null);
      if (!response.ok || typeof data?.answer !== 'string' || !data.answer.trim()) {
        update({ error: typeof data?.error === 'string' ? data.error : '本地研究服务没有返回有效结果，请检查服务版本。' });
      } else {
        update({ reply: data });
      }
    } catch {
      update({ error: controller.signal.aborted ? '等待结果超时，后台任务可能仍在运行。' : '无法连接本地研究服务，请确认 Rinko 正在运行。' });
    } finally {
      window.clearTimeout(timer);
      if (active.current === controller) active.current = null;
    }
  }

  function reset() {
    active.current?.abort();
    active.current = null;
    setDraft('');
    setTurns([]);
  }

  return { turns, draft, setDraft, pending, send, reset };
}
