import React from 'react';
import { Menu, Moon, SlidersHorizontal, Sun } from 'lucide-react';
import { AnimatePresence, MotionConfig, motion } from 'motion/react';
import { AmbientBackdrop } from './components/layout/AmbientBackdrop';
import { CommandPalette } from './components/layout/CommandPalette';
import { RightInspector } from './components/layout/RightInspector';
import { Sidebar } from './components/layout/Sidebar';
import { ThemeProvider, useTheme } from './context/ThemeContext';
import { WorkspaceProvider, useWorkspace } from './context/WorkspaceContext';
import { GrowthView } from './views/GrowthView';
import { HomeView } from './views/HomeView';
import { LabView } from './views/LabView';
import { MemoryView } from './views/MemoryView';
import { ResearchView } from './views/ResearchView';
import { ScienceView } from './views/ScienceView';
import { SettingsView } from './views/SettingsView';

const WorkspaceShell: React.FC = () => {
  const { effectiveMode, toggleDayNight, effectiveReducedMotion } = useTheme();
  const { page, inspectorOpen, setInspectorOpen, setMobileNavOpen } = useWorkspace();

  const renderPage = () => {
    switch (page) {
      case 'home':
        return <HomeView />;
      case 'lab':
        return <LabView />;
      case 'science':
        return <ScienceView />;
      case 'research':
        return <ResearchView />;
      case 'memory':
        return <MemoryView />;
      case 'growth':
        return <GrowthView />;
      case 'settings':
        return <SettingsView />;
    }
  };

  return (
    <MotionConfig reducedMotion={effectiveReducedMotion ? 'always' : 'user'}>
      <div className="relative flex h-screen w-screen overflow-hidden">
        <AmbientBackdrop />

        {/* Left Collapsible Navigation Rail */}
        <Sidebar />

        {/* Main Center Workspace */}
        <div className="relative z-10 flex min-w-0 flex-1 flex-col overflow-hidden">
          {/* Minimalist Floating Top Controls (No website navbar) */}
          <div className="flex h-12 shrink-0 items-center justify-between px-3 sm:px-5">
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setMobileNavOpen(true)}
                aria-label="打开导航菜单"
                className="flex h-8 w-8 items-center justify-center rounded-lg text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] md:hidden"
              >
                <Menu size={17} />
              </button>
            </div>

            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={toggleDayNight}
                title={effectiveMode === 'light' ? '切换为夜间模式' : '切换为日间模式'}
                aria-label={effectiveMode === 'light' ? '切换为夜间模式' : '切换为日间模式'}
                className="flex h-8 w-8 items-center justify-center rounded-lg text-[var(--text-secondary)] transition-colors hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
              >
                {effectiveMode === 'light' ? (
                  <Moon size={15.5} strokeWidth={1.65} />
                ) : (
                  <Sun size={15.5} strokeWidth={1.65} />
                )}
              </button>

              <button
                type="button"
                onClick={() => setInspectorOpen((v) => !v)}
                title="展开或收起右侧技术信息栏 (Ctrl+I)"
                aria-label="切换右侧技术信息栏"
                className="flex h-8 items-center gap-1.5 rounded-lg px-2.5 text-[12.5px] transition-colors hover:bg-[var(--bg-hover)]"
                style={{
                  color: inspectorOpen ? 'var(--accent)' : 'var(--text-secondary)',
                  backgroundColor: inspectorOpen ? 'var(--bg-active)' : 'transparent',
                }}
              >
                <SlidersHorizontal size={14.5} strokeWidth={1.65} />
                <span className="hidden sm:inline">信息栏</span>
              </button>
            </div>
          </div>

          {/* Scrollable Main View */}
          <main className="flex-1 overflow-y-auto">
            <AnimatePresence mode="wait">
              <motion.div
                key={page}
                initial={{ opacity: 0, y: 4 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -4 }}
                transition={{ duration: 0.2, ease: [0.22, 1, 0.36, 1] }}
              >
                {renderPage()}
              </motion.div>
            </AnimatePresence>
          </main>
        </div>

        {/* Right On-Demand Inspector */}
        <RightInspector />

        {/* Command Palette (Ctrl+K) */}
        <CommandPalette />
      </div>
    </MotionConfig>
  );
};

export const App: React.FC = () => {
  return (
    <ThemeProvider>
      <WorkspaceProvider>
        <WorkspaceShell />
      </WorkspaceProvider>
    </ThemeProvider>
  );
};

export default App;
