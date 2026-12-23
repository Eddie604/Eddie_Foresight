import React from 'react';
import {
  Activity,
  Atom,
  BookOpen,
  BrainCircuit,
  FlaskConical,
  Home,
  PanelLeftClose,
  PanelLeftOpen,
  Plus,
  Search,
  Settings,
  Star,
  User,
} from 'lucide-react';
import { useTheme } from '../../context/ThemeContext';
import { useWorkspace } from '../../context/WorkspaceContext';
import { RinkoEmblem } from '../emblem/RinkoEmblem';
import type { NavPage } from '../../types/rinko';

export const Sidebar: React.FC = () => {
  const { prefs, updatePrefs, effectiveTheme, effectiveMode, effectiveReducedMotion } = useTheme();
  const {
    page,
    setPage,
    setCommandOpen,
    resetSession,
    research,
    recentSessions,
    historyRuns,
    starred,
    setActiveRunUid,
    config,
    sessionRuns,
    emblemState,
    mobileNavOpen,
    setMobileNavOpen,
  } = useWorkspace();

  const collapsed = prefs.sidebarCollapsed;

  const navItems: Array<{ id: NavPage; label: string; icon: React.ReactNode }> = [
    { id: 'home', label: '工作空间', icon: <Home size={16} strokeWidth={1.65} /> },
    { id: 'lab', label: '实验室', icon: <FlaskConical size={16} strokeWidth={1.65} /> },
    { id: 'science', label: '数理创造', icon: <Atom size={16} strokeWidth={1.65} /> },
    { id: 'research', label: '自主研究', icon: <BookOpen size={16} strokeWidth={1.65} /> },
    { id: 'memory', label: '知识与记忆', icon: <BrainCircuit size={16} strokeWidth={1.65} /> },
    { id: 'growth', label: '成长中心', icon: <Activity size={16} strokeWidth={1.65} /> },
  ];

  const handleNav = (id: NavPage) => {
    setPage(id);
    setMobileNavOpen(false);
  };

  const handleNewSession = () => {
    resetSession();
    research.reset();
    setPage('home');
    setMobileNavOpen(false);
  };

  const sidebarContent = (
    <aside
      aria-label="主导航栏"
      className="flex h-full flex-col select-none transition-[width] ease-out"
      style={{
        width: collapsed ? 'var(--sidebar-collapsed)' : 'var(--sidebar-width)',
        backgroundColor: 'var(--bg-sidebar)',
        borderRight: '1px solid var(--border-subtle)',
        transitionDuration: 'var(--dur-sidebar)',
      }}
    >
      {/* Top Brand Header */}
      <div
        className={`flex items-center px-3 ${
          collapsed ? 'flex-col gap-1.5 py-2.5' : 'h-14 justify-between'
        }`}
      >
        <button
          type="button"
          onClick={() => handleNav('home')}
          title="凛子 Rinko"
          className={`flex items-center gap-2.5 rounded-lg text-left transition-colors hover:bg-[var(--bg-hover)] ${
            collapsed ? 'justify-center p-1.5' : 'px-1.5 py-1'
          }`}
        >
          <RinkoEmblem
            theme={effectiveTheme}
            mode={effectiveMode}
            state={research.pending ? 'computing' : emblemState}
            quality={prefs.emblemQuality}
            reducedMotion={effectiveReducedMotion}
            size={26}
            compact
          />
          {!collapsed && (
            <div className="flex items-baseline gap-1.5">
              <span className="text-[15px] font-medium tracking-tight text-[var(--text-primary)]">
                凛子
              </span>
              <span className="text-[12px] text-[var(--text-muted)]">Rinko</span>
            </div>
          )}
        </button>
        <button
          type="button"
          onClick={() => updatePrefs({ sidebarCollapsed: !collapsed })}
          title={collapsed ? '展开侧边栏 (Ctrl+B)' : '折叠侧边栏 (Ctrl+B)'}
          aria-label={collapsed ? '展开侧边栏' : '折叠侧边栏'}
          className="flex h-8 w-8 items-center justify-center rounded-lg text-[var(--text-secondary)] transition-colors hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
        >
          {collapsed ? (
            <PanelLeftOpen size={16} strokeWidth={1.65} />
          ) : (
            <PanelLeftClose size={16} strokeWidth={1.65} />
          )}
        </button>
      </div>

      {/* Primary Actions: New Session + Search */}
      <div className="px-2.5 pb-2 space-y-1">
        <button
          type="button"
          onClick={handleNewSession}
          title="新建会话"
          className={`flex w-full items-center gap-2.5 rounded-[var(--radius-sm)] px-2.5 py-2 text-[14px] transition-colors hover:bg-[var(--bg-hover)] ${
            collapsed ? 'justify-center px-0' : ''
          }`}
          style={{ color: 'var(--text-primary)', fontWeight: 500 }}
        >
          <Plus size={16} strokeWidth={1.75} className="shrink-0 text-[var(--accent)]" />
          {!collapsed && <span>新建会话</span>}
        </button>

        <button
          type="button"
          onClick={() => {
            setCommandOpen(true);
            setMobileNavOpen(false);
          }}
          title="搜索 (Ctrl+K)"
          className={`flex w-full items-center justify-between rounded-[var(--radius-sm)] px-2.5 py-1.5 text-[13.5px] text-[var(--text-secondary)] transition-colors hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)] ${
            collapsed ? 'justify-center px-0' : ''
          }`}
        >
          <span className="flex items-center gap-2.5">
            <Search size={15} strokeWidth={1.65} className="shrink-0" />
            {!collapsed && <span>搜索</span>}
          </span>
          {!collapsed && <kbd className="kbd-chip">Ctrl K</kbd>}
        </button>
      </div>

      {/* Primary Navigation */}
      <nav className="px-2.5 space-y-0.5" aria-label="功能视图">
        {navItems.map((item) => {
          const active = page === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => handleNav(item.id)}
              title={collapsed ? item.label : undefined}
              className={`flex w-full items-center gap-2.5 rounded-[var(--radius-sm)] px-2.5 py-2 text-[14px] transition-colors ${
                collapsed ? 'justify-center px-0' : ''
              }`}
              style={{
                backgroundColor: active ? 'var(--bg-active)' : 'transparent',
                color: active ? 'var(--text-primary)' : 'var(--text-secondary)',
                fontWeight: active ? 500 : 400,
              }}
            >
              <span
                className="shrink-0"
                style={{ color: active ? 'var(--accent)' : 'inherit' }}
              >
                {item.icon}
              </span>
              {!collapsed && <span className="truncate">{item.label}</span>}
            </button>
          );
        })}
      </nav>

      {/* Scrollable Contextual Lists (Hidden when collapsed) */}
      {!collapsed && (
        <div className="mt-4 flex-1 overflow-y-auto px-3 space-y-5">
          {recentSessions.length === 0 && historyRuns.length === 0 && starred.length === 0 ? (
            <p className="px-1 pt-2 text-[12px] leading-relaxed text-[var(--text-muted)]">
              运行或收藏实验后，最近会话、实验与书签将显示在此处。
            </p>
          ) : (
            <>
              {/* 最近会话 */}
              {recentSessions.length > 0 && (
                <section>
                  <h3 className="mb-1.5 px-1 text-[11.5px] font-medium text-[var(--text-muted)]">
                    最近会话
                  </h3>
                  <ul className="space-y-0.5">
                    {recentSessions.slice(0, 4).map((s) => (
                      <li key={s.id}>
                        <button
                          type="button"
                          onClick={() => {
                            const match = [...historyRuns]
                              .reverse()
                              .find((r) => (r.sessionId || `imported-${r.model}-${r.task}`) === s.id);
                            if (match) {
                              setActiveRunUid(match.uid);
                              handleNav('lab');
                            }
                          }}
                          className="flex w-full items-center justify-between rounded-[var(--radius-sm)] px-1.5 py-1.5 text-left text-[12.5px] text-[var(--text-secondary)] transition-colors hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
                        >
                          <span className="truncate pr-2">{s.title}</span>
                          <span className="shrink-0 font-mono text-[11px] tabular-nums text-[var(--text-muted)]">
                            {s.rounds}轮
                          </span>
                        </button>
                      </li>
                    ))}
                  </ul>
                </section>
              )}

              {/* 最近实验 */}
              {historyRuns.length > 0 && (
                <section>
                  <h3 className="mb-1.5 px-1 text-[11.5px] font-medium text-[var(--text-muted)]">
                    最近实验
                  </h3>
                  <ul className="space-y-0.5">
                    {historyRuns
                      .slice(-4)
                      .reverse()
                      .map((r) => {
                        const acc = ((96 - r.errors) / 96) * 100;
                        return (
                          <li key={r.uid}>
                            <button
                              type="button"
                              onClick={() => {
                                setActiveRunUid(r.uid);
                                handleNav('lab');
                              }}
                              className="flex w-full items-center justify-between rounded-[var(--radius-sm)] px-1.5 py-1.5 text-left text-[12.5px] text-[var(--text-secondary)] transition-colors hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
                            >
                              <span className="truncate pr-2">
                                {r.model} · #{r.seed}
                              </span>
                              <span className="shrink-0 font-mono text-[11px] tabular-nums text-[var(--text-muted)]">
                                {acc.toFixed(0)}%
                              </span>
                            </button>
                          </li>
                        );
                      })}
                  </ul>
                </section>
              )}

              {/* 收藏项目 */}
              {starred.length > 0 && (
                <section>
                  <h3 className="mb-1.5 px-1 text-[11.5px] font-medium text-[var(--text-muted)]">
                    收藏项目
                  </h3>
                  <ul className="space-y-0.5">
                    {starred.slice(0, 4).map((item) => (
                      <li key={item.id}>
                        <button
                          type="button"
                          onClick={() => {
                            if (item.kind === 'run' && typeof item.payload?.uid === 'string') {
                              setActiveRunUid(item.payload.uid);
                              handleNav('lab');
                            } else if (item.kind === 'snapshot') {
                              handleNav('memory');
                            } else {
                              handleNav('research');
                            }
                          }}
                          className="flex w-full items-center gap-1.5 rounded-[var(--radius-sm)] px-1.5 py-1.5 text-left text-[12.5px] text-[var(--text-secondary)] transition-colors hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
                        >
                          <Star size={12} className="shrink-0 text-[var(--accent)]" />
                          <span className="truncate">{item.label}</span>
                        </button>
                      </li>
                    ))}
                  </ul>
                </section>
              )}
            </>
          )}
        </div>
      )}

      {collapsed && <div className="flex-1" />}

      {/* Fixed Bottom Area */}
      <div
        className="mt-auto px-2.5 py-2.5 space-y-1"
        style={{ borderTop: '1px solid var(--border-subtle)' }}
      >
        {!collapsed && (
          <div className="flex items-center justify-between rounded-[var(--radius-sm)] px-2 py-1.5 text-[12px] text-[var(--text-secondary)]">
            <span className="flex items-center gap-2 truncate">
              <span
                className="h-1.5 w-1.5 shrink-0 rounded-full"
                style={{ backgroundColor: 'var(--viz-ok)' }}
              />
              <span className="truncate">本地离线 · {page === 'home' && research.turns.length > 0 ? '研究对话' : config.model.toUpperCase()}</span>
            </span>
            <span className="shrink-0 font-mono text-[11px] tabular-nums text-[var(--text-muted)]">
              {research.pending ? '计算中' : page === 'home' && research.turns.length > 0
                ? '可追问'
                : sessionRuns.length > 0 ? `R${sessionRuns.at(-1)?.round}` : '待命'}
            </span>
          </div>
        )}

        <button
          type="button"
          onClick={() => handleNav('settings')}
          title={collapsed ? '设置' : undefined}
          className={`flex w-full items-center gap-2.5 rounded-[var(--radius-sm)] px-2.5 py-1.5 text-[13.5px] transition-colors ${
            collapsed ? 'justify-center px-0' : ''
          }`}
          style={{
            backgroundColor: page === 'settings' ? 'var(--bg-active)' : 'transparent',
            color: page === 'settings' ? 'var(--text-primary)' : 'var(--text-secondary)',
            fontWeight: page === 'settings' ? 500 : 400,
          }}
        >
          <Settings
            size={15}
            strokeWidth={1.65}
            className="shrink-0"
            style={{ color: page === 'settings' ? 'var(--accent)' : 'inherit' }}
          />
          {!collapsed && <span>设置</span>}
        </button>

        <button
          type="button"
          onClick={() => handleNav('settings')}
          title={collapsed ? prefs.userName : undefined}
          className={`flex w-full items-center gap-2.5 rounded-[var(--radius-sm)] px-2.5 py-1.5 text-left transition-colors hover:bg-[var(--bg-hover)] ${
            collapsed ? 'justify-center px-0' : ''
          }`}
        >
          <span
            className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-[11.5px] font-medium"
            style={{
              backgroundColor: 'var(--bg-subtle)',
              color: 'var(--text-primary)',
              border: '1px solid var(--border-subtle)',
            }}
          >
            {prefs.userName.slice(0, 1) || <User size={12} />}
          </span>
          {!collapsed && (
            <div className="min-w-0 flex-1">
              <div className="truncate text-[13px] font-medium text-[var(--text-primary)]">
                {prefs.userName}
              </div>
              <div className="truncate text-[11px] text-[var(--text-muted)]">
                本机研究空间
              </div>
            </div>
          )}
        </button>
      </div>
    </aside>
  );

  return (
    <>
      {/* Desktop / Tablet Persistent Rail */}
      <div className="hidden md:block h-full shrink-0 z-20">{sidebarContent}</div>

      {/* Mobile Slide-Over Drawer */}
      {mobileNavOpen && (
        <div className="fixed inset-0 z-50 flex md:hidden">
          <div
            className="fixed inset-0 bg-black/35 backdrop-blur-[2px]"
            onClick={() => setMobileNavOpen(false)}
          />
          <div className="relative z-10 h-full">{sidebarContent}</div>
        </div>
      )}
    </>
  );
};
