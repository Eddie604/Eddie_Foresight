import React, { useEffect, useMemo, useState } from 'react';
import { BookOpen, ExternalLink } from 'lucide-react';

interface ReportPayload {
  title: string;
  available: boolean;
  markdown: string;
  readme: string;
}

function renderInline(text: string): React.ReactNode {
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return parts.map((part, idx) => {
    if (part.startsWith('**') && part.endsWith('**')) {
      return (
        <strong key={idx} className="font-medium text-[var(--text-primary)]">
          {part.slice(2, -2)}
        </strong>
      );
    }
    if (part.startsWith('`') && part.endsWith('`')) {
      return (
        <code
          key={idx}
          className="rounded px-1.5 py-0.5 font-mono text-[12.5px]"
          style={{ backgroundColor: 'var(--bg-subtle)' }}
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    return <React.Fragment key={idx}>{part}</React.Fragment>;
  });
}

export const ResearchView: React.FC = () => {
  const [data, setData] = useState<ReportPayload | null>(null);

  useEffect(() => {
    fetch('/api/research-report')
      .then((r) => (r.ok ? r.json() : null))
      .then((d: ReportPayload | null) => {
        if (d) setData(d);
      })
      .catch(() => {});
  }, []);

  const blocks = useMemo(() => {
    if (!data?.markdown) return [];
    const lines = data.markdown.split(/\r?\n/);
    const out: Array<
      | { type: 'h1' | 'h2' | 'h3' | 'p' | 'li'; text: string }
      | { type: 'table'; headers: string[]; rows: string[][] }
    > = [];
    let i = 0;
    while (i < lines.length) {
      const line = lines[i].trim();
      if (!line) {
        i++;
        continue;
      }
      if (line.startsWith('|') && i + 1 < lines.length && lines[i + 1].trim().startsWith('|---')) {
        const parseRow = (s: string) =>
          s
            .replace(/^\|/, '')
            .replace(/\|$/, '')
            .split('|')
            .map((c) => c.trim());
        const headers = parseRow(line);
        i += 2;
        const rows: string[][] = [];
        while (i < lines.length && lines[i].trim().startsWith('|')) {
          rows.push(parseRow(lines[i].trim()));
          i++;
        }
        out.push({ type: 'table', headers, rows });
        continue;
      }
      if (line.startsWith('### ')) {
        out.push({ type: 'h3', text: line.slice(4) });
      } else if (line.startsWith('## ')) {
        out.push({ type: 'h2', text: line.slice(3) });
      } else if (line.startsWith('# ')) {
        out.push({ type: 'h1', text: line.slice(2) });
      } else if (line.startsWith('- ') || /^\d+\.\s/.test(line)) {
        out.push({ type: 'li', text: line.replace(/^(-|\d+\.)\s+/, '') });
      } else {
        out.push({ type: 'p', text: line });
      }
      i++;
    }
    return out;
  }, [data]);

  const chapters = useMemo(
    () =>
      blocks.filter(
        (b): b is { type: 'h2'; text: string } =>
          b.type === 'h2' && /^[一二三四五六七八九十]/.test(b.text)
      ),
    [blocks]
  );

  return (
    <div className="mx-auto max-w-[1060px] px-4 sm:px-8 py-7 space-y-6">
      <header className="flex flex-wrap items-start justify-between gap-4">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <BookOpen size={18} className="text-[var(--accent)]" />
            <h1 className="text-[24px] tracking-tight text-[var(--text-primary)]" style={{ fontWeight: 500 }}>
              自主研究与实验复核
            </h1>
          </div>
          <p className="text-[14px] text-[var(--text-secondary)]">
            Foresight 联合研究报告归档与跨任务费用复核工具
          </p>
        </div>

        <a
          href="/review"
          target="_blank"
          rel="noopener noreferrer"
          className="inline-flex items-center gap-1.5 rounded-[var(--radius-sm)] px-3.5 py-2 text-[13px] font-medium"
          style={{ backgroundColor: 'var(--accent)', color: 'var(--accent-fg)' }}
        >
          <span>打开交互式实验复核</span>
          <ExternalLink size={14} />
        </a>
      </header>

      {/* Quiet Editorial Boundary Footnote */}
      <p
        className="pl-3 text-[13px] text-[var(--text-secondary)]"
        style={{ borderLeft: '2px solid var(--accent)' }}
      >
        当前系统未启用脱离受控接口的“完全自主开放式科研”或自动代码改写。以下展示随项目原始归档且通过 SHA-256 校验的真实研究报告。
      </p>

      {/* Quiet Typographic Chapter Index */}
      {chapters.length > 0 && (
        <nav
          aria-label="研究报告章节目录"
          className="flex flex-wrap items-center gap-x-5 gap-y-1.5 py-2 text-[12.5px]"
          style={{
            borderTop: '1px solid var(--border-subtle)',
            borderBottom: '1px solid var(--border-subtle)',
          }}
        >
          {chapters.map((h, i) => (
            <a
              key={i}
              href={`#sec-${i}`}
              className="text-[var(--text-secondary)] transition-colors hover:text-[var(--accent)]"
            >
              {h.text}
            </a>
          ))}
        </nav>
      )}

      {/* Editorial Report Body */}
      <article
        className="rounded-[var(--radius-lg)] p-5 sm:p-8 space-y-4 leading-[1.78]"
        style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)' }}
      >
        {!data ? (
          <p className="text-[14px] text-[var(--text-muted)]">正在加载研究报告…</p>
        ) : (
          blocks.map((b, idx) => {
            if (b.type === 'h1') {
              return (
                <h2 key={idx} className="text-[22px] font-medium text-[var(--text-primary)] pt-1">
                  {b.text}
                </h2>
              );
            }
            if (b.type === 'h2') {
              const secIdx = chapters.findIndex((h) => h.text === b.text);
              const isChapter = secIdx !== -1;
              return (
                <h3
                  key={idx}
                  id={isChapter ? `sec-${secIdx}` : undefined}
                  className={
                    isChapter
                      ? 'pt-4 text-[17.5px] font-medium text-[var(--text-primary)]'
                      : 'text-[15px] text-[var(--text-secondary)] pb-2'
                  }
                  style={isChapter ? { borderTop: '1px solid var(--border-subtle)' } : undefined}
                >
                  {b.text}
                </h3>
              );
            }
            if (b.type === 'h3') {
              return (
                <h4 key={idx} className="pt-2 text-[15px] font-medium text-[var(--text-primary)]">
                  {b.text}
                </h4>
              );
            }
            if (b.type === 'li') {
              return (
                <p key={idx} className="pl-4 text-[14.5px] text-[var(--text-secondary)]">
                  • {renderInline(b.text)}
                </p>
              );
            }
            if (b.type === 'table') {
              return (
                <div key={idx} className="overflow-x-auto py-2">
                  <table className="w-full text-left text-[13px] tabular-nums">
                    <thead>
                      <tr
                        className="text-[12px] text-[var(--text-muted)]"
                        style={{ borderBottom: '1px solid var(--border-strong)' }}
                      >
                        {b.headers.map((h, hi) => (
                          <th key={hi} className="py-2 pr-4 font-medium">
                            {h}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {b.rows.map((row, ri) => (
                        <tr key={ri} style={{ borderBottom: '1px solid var(--border-subtle)' }}>
                          {row.map((cell, ci) => (
                            <td key={ci} className="py-2 pr-4 text-[var(--text-secondary)]">
                              {cell}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              );
            }
            return (
              <p key={idx} className="text-[15px] text-[var(--text-secondary)]">
                {renderInline(b.text)}
              </p>
            );
          })
        )}
      </article>
    </div>
  );
};
