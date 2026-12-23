import { useResearchThread } from './useResearchThread';
import React, { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react';
import type {
  ApiMeta,
  EmblemState,
  ModelId,
  NavPage,
  RunRecord,
  RunResult,
  SessionSummary,
  StarredItem,
  TaskId,
} from '../types/rinko';
import { useTheme } from './ThemeContext';

const HISTORY_KEY = 'rinko.history.v1';
const STARRED_KEY = 'rinko.starred.v1';

interface RunConfig {
  model: ModelId;
  task: TaskId;
  seed: number;
  path: number;
  generation: number;
  prior: boolean;
}

interface WorkspaceContextValue {
  research: ReturnType<typeof useResearchThread>;
  meta: ApiMeta | null;
  page: NavPage;
  setPage: (p: NavPage) => void;
  inspectorOpen: boolean;
  setInspectorOpen: (open: boolean | ((prev: boolean) => boolean)) => void;
  commandOpen: boolean;
  setCommandOpen: (open: boolean | ((prev: boolean) => boolean)) => void;
  mobileNavOpen: boolean;
  setMobileNavOpen: (open: boolean) => void;

  config: RunConfig;
  setConfig: (patch: Partial<RunConfig>) => void;
  randomizeSeed: () => number;

  sessionId: string | null;
  sessionRuns: RunRecord[];
  historyRuns: RunRecord[];
  activeRun: RunRecord | null;
  setActiveRunUid: (uid: string | null) => void;

  emblemState: EmblemState;
  setEmblemState: (s: EmblemState) => void;
  busy: boolean;
  errorMsg: string | null;
  setErrorMsg: (msg: string | null) => void;

  canContinueSession: boolean;
  runExperiment: (override?: Partial<RunConfig> & { forceNewSession?: boolean; rounds?: number; navigateToLab?: boolean }) => Promise<RunRecord | null>;
  resetSession: () => void;
  importRunsJson: (jsonText: string) => { imported: number; error?: string };
  clearHistory: () => void;

  recentSessions: SessionSummary[];
  starred: StarredItem[];
  toggleStar: (item: StarredItem) => void;
  isStarred: (id: string) => boolean;
}

const WorkspaceContext = createContext<WorkspaceContextValue | null>(null);

function loadJson<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    return raw ? (JSON.parse(raw) as T) : fallback;
  } catch {
    return fallback;
  }
}

export const WorkspaceProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const research = useResearchThread();
  const { prefs, updatePrefs } = useTheme();
  const [meta, setMeta] = useState<ApiMeta | null>(null);
  const [page, setPage] = useState<NavPage>('home');
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [commandOpen, setCommandOpen] = useState(false);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  const [config, setConfigState] = useState<RunConfig>({
    model: prefs.defaultModel,
    task: prefs.defaultTask,
    seed: 727,
    path: 0,
    generation: 16,
    prior: false,
  });

  const [sessionId, setSessionId] = useState<string | null>(null);
  const [sessionMeta, setSessionMeta] = useState<{
    model: ModelId;
    task: TaskId;
    path: number;
    generation: number;
    prior: boolean;
  } | null>(null);
  const [sessionRuns, setSessionRuns] = useState<RunRecord[]>([]);
  const [historyRuns, setHistoryRuns] = useState<RunRecord[]>(() =>
    loadJson<RunRecord[]>(HISTORY_KEY, [])
  );
  const [activeRunUid, setActiveRunUid] = useState<string | null>(null);
  const [starred, setStarred] = useState<StarredItem[]>(() =>
    loadJson<StarredItem[]>(STARRED_KEY, [])
  );

  const [emblemState, setEmblemState] = useState<EmblemState>('idle');
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    fetch('/api/meta')
      .then((r) => (r.ok ? r.json() : null))
      .then((data: ApiMeta | null) => {
        if (data) setMeta(data);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem(HISTORY_KEY, JSON.stringify(historyRuns.slice(-80)));
    } catch {
      // Ignore quota errors
    }
  }, [historyRuns]);

  useEffect(() => {
    try {
      localStorage.setItem(STARRED_KEY, JSON.stringify(starred));
    } catch {
      // Ignore quota errors
    }
  }, [starred]);

  // Global keyboard shortcuts (Ctrl+K search, Ctrl+I inspector, Ctrl+B sidebar)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setCommandOpen((v) => !v);
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'i') {
        e.preventDefault();
        setInspectorOpen((v) => !v);
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'b') {
        e.preventDefault();
        updatePrefs({ sidebarCollapsed: !prefs.sidebarCollapsed });
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [prefs.sidebarCollapsed, updatePrefs]);

  const setConfig = useCallback((patch: Partial<RunConfig>) => {
    setConfigState((prev) => ({ ...prev, ...patch }));
  }, []);

  const randomizeSeed = useCallback(() => {
    const buf = new Uint32Array(1);
    crypto.getRandomValues(buf);
    const next = buf[0] % 2147483648;
    setConfigState((prev) => ({ ...prev, seed: next }));
    return next;
  }, []);

  const canContinueSession = useMemo(() => {
    if (!sessionId || !sessionMeta || sessionRuns.length === 0) return false;
    if (sessionMeta.model !== config.model || sessionMeta.task !== config.task) return false;
    if (
      config.model === 'transplant' &&
      (sessionMeta.path !== config.path ||
        sessionMeta.generation !== config.generation ||
        sessionMeta.prior !== config.prior)
    ) {
      return false;
    }
    return true;
  }, [sessionId, sessionMeta, sessionRuns.length, config]);

  const activeRun = useMemo(() => {
    if (activeRunUid) {
      const found =
        sessionRuns.find((r) => r.uid === activeRunUid) ||
        historyRuns.find((r) => r.uid === activeRunUid);
      if (found) return found;
    }
    return sessionRuns.at(-1) ?? historyRuns.at(-1) ?? null;
  }, [activeRunUid, sessionRuns, historyRuns]);

  const runExperiment = useCallback(
    async (
      override?: Partial<RunConfig> & {
        forceNewSession?: boolean;
        rounds?: number;
        navigateToLab?: boolean;
      }
    ): Promise<RunRecord | null> => {
      if (busy) return null;
      const merged: RunConfig = {
        ...config,
        ...override,
      };
      const totalRounds = Math.max(1, Math.min(8, override?.rounds ?? 1));
      setBusy(true);
      setErrorMsg(null);
      setEmblemState('thinking');
      await new Promise((r) => window.setTimeout(r, 140));
      setEmblemState('computing');

      let curSession = override?.forceNewSession ? null : sessionId;
      let curSessionMeta = override?.forceNewSession ? null : sessionMeta;
      let curRound = sessionRuns.at(-1)?.round ?? 0;

      // Check continuity against current session
      if (
        curSession &&
        curSessionMeta &&
        (curSessionMeta.model !== merged.model ||
          curSessionMeta.task !== merged.task ||
          (merged.model === 'transplant' &&
            (curSessionMeta.path !== merged.path ||
              curSessionMeta.generation !== merged.generation ||
              curSessionMeta.prior !== merged.prior)))
      ) {
        curSession = null;
        curSessionMeta = null;
        curRound = 0;
      }

      let lastRecord: RunRecord | null = null;
      let curSeed = merged.seed;
      const newSessionBatch: RunRecord[] = [];

      try {
        for (let step = 0; step < totalRounds; step++) {
          const payload: Record<string, unknown> = {
            model: merged.model,
            task: merged.task,
            seed: curSeed,
            session: curSession,
            round: curSession ? curRound : undefined,
          };
          if (merged.model === 'transplant') {
            payload.path = merged.path;
            payload.generation = merged.generation;
            payload.prior = merged.prior;
          }

          const resp = await fetch('/run', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
          });
          const data = (await resp.json()) as { session?: string; result?: RunResult; error?: string };
          if (!resp.ok || !data.result || !data.session) {
            throw new Error(data.error || '实验执行失败');
          }

          if (!curSession) {
            setSessionRuns([]);
          }
          curSession = data.session;
          curRound = data.result.round;
          curSessionMeta = {
            model: merged.model,
            task: merged.task,
            path: merged.model === 'transplant' ? merged.path : 0,
            generation: merged.model === 'transplant' ? merged.generation : 16,
            prior: merged.model === 'transplant' ? merged.prior : false,
          };

          const record: RunRecord = {
            ...data.result,
            uid: `${curSession}-${data.result.round}-${Date.now()}-${step}`,
            sessionId: curSession,
            timestamp: new Date().toISOString(),
            path: curSessionMeta.path,
            generation: curSessionMeta.generation,
            prior: curSessionMeta.prior,
          };
          newSessionBatch.push(record);
          lastRecord = record;
          curSeed = (curSeed + 1) % 2147483648;
        }

        if (lastRecord) {
          setEmblemState('learning');
          setSessionId(curSession);
          setSessionMeta(curSessionMeta);
          setSessionRuns((prev) =>
            override?.forceNewSession || curRound === newSessionBatch.length
              ? newSessionBatch
              : [...prev, ...newSessionBatch]
          );
          setHistoryRuns((prev) => [...prev, ...newSessionBatch].slice(-80));
          setActiveRunUid(lastRecord.uid);
          setConfigState({ ...merged, seed: curSeed });
          if (override?.navigateToLab) {
            setPage('lab');
          }
          window.setTimeout(() => {
            setEmblemState('completed');
            window.setTimeout(() => setEmblemState('idle'), 1600);
          }, 600);
        }
        return lastRecord;
      } catch (err) {
        const message = err instanceof Error ? err.message : '运行出现异常';
        setErrorMsg(message);
        setEmblemState('error');
        return null;
      } finally {
        setBusy(false);
      }
    },
    [busy, config, sessionId, sessionMeta, sessionRuns]
  );

  const resetSession = useCallback(() => {
    setSessionId(null);
    setSessionMeta(null);
    setSessionRuns([]);
    setActiveRunUid(null);
    setErrorMsg(null);
    setEmblemState('idle');
  }, []);

  const importRunsJson = useCallback((jsonText: string) => {
    try {
      const parsed = JSON.parse(jsonText);
      const arr = Array.isArray(parsed) ? parsed : [parsed];
      const valid: RunRecord[] = [];
      for (const item of arr) {
        if (
          item &&
          typeof item === 'object' &&
          typeof item.model === 'string' &&
          typeof item.task === 'string' &&
          Array.isArray(item.predictions) &&
          Array.isArray(item.labels) &&
          Array.isArray(item.inputs)
        ) {
          valid.push({
            ...(item as RunResult),
            uid: `imp-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
            sessionId: null,
            timestamp: typeof item.timestamp === 'string' ? item.timestamp : new Date().toISOString(),
            imported: true,
          });
        }
      }
      if (valid.length === 0) {
        return { imported: 0, error: '未识别到有效的 Rinko 运行记录 JSON 格式（需包含 model, task, inputs, predictions, labels）' };
      }
      setHistoryRuns((prev) => [...prev, ...valid].slice(-80));
      setActiveRunUid(valid.at(-1)!.uid);
      return { imported: valid.length };
    } catch {
      return { imported: 0, error: 'JSON 文件解析失败，请确认文件内容格式正确' };
    }
  }, []);

  const clearHistory = useCallback(() => {
    setHistoryRuns([]);
    setActiveRunUid(null);
  }, []);

  const recentSessions: SessionSummary[] = useMemo(() => {
    const map = new Map<string, SessionSummary>();
    for (const r of historyRuns) {
      const key = r.sessionId || `imported-${r.model}-${r.task}`;
      const acc = ((96 - r.errors) / 96) * 100;
      const existing = map.get(key);
      if (!existing) {
        map.set(key, {
          id: key,
          title: `${r.model.toUpperCase()} · ${r.task === 'boundary' ? '边界判断' : r.task === 'switch' ? '条件切换' : '三值组合'}`,
          model: r.model,
          task: r.task,
          rounds: 1,
          lastAccuracy: acc,
          updatedAt: r.timestamp,
          path: r.path ?? 0,
          generation: r.generation ?? 16,
          prior: r.prior ?? false,
        });
      } else {
        existing.rounds += 1;
        existing.lastAccuracy = acc;
        existing.updatedAt = r.timestamp;
      }
    }
    return Array.from(map.values()).reverse().slice(0, 6);
  }, [historyRuns]);

  const toggleStar = useCallback((item: StarredItem) => {
    setStarred((prev) => {
      const exists = prev.some((x) => x.id === item.id);
      if (exists) return prev.filter((x) => x.id !== item.id);
      return [item, ...prev].slice(0, 20);
    });
  }, []);

  const isStarred = useCallback(
    (id: string) => starred.some((x) => x.id === id),
    [starred]
  );

  return (
    <WorkspaceContext.Provider
      value={{
        research,
        meta,
        page,
        setPage,
        inspectorOpen,
        setInspectorOpen,
        commandOpen,
        setCommandOpen,
        mobileNavOpen,
        setMobileNavOpen,
        config,
        setConfig,
        randomizeSeed,
        sessionId,
        sessionRuns,
        historyRuns,
        activeRun,
        setActiveRunUid,
        emblemState,
        setEmblemState,
        busy,
        errorMsg,
        setErrorMsg,
        canContinueSession,
        runExperiment,
        resetSession,
        importRunsJson,
        clearHistory,
        recentSessions,
        starred,
        toggleStar,
        isStarred,
      }}
    >
      {children}
    </WorkspaceContext.Provider>
  );
};

export function useWorkspace(): WorkspaceContextValue {
  const ctx = useContext(WorkspaceContext);
  if (!ctx) throw new Error('useWorkspace must be used inside WorkspaceProvider');
  return ctx;
}
