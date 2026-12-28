import { ChevronDown, History, Moon, Sun } from 'lucide-react';
import { formatRunLabel } from '../format';
import type { RunSummary, ThemeMode, WorkspaceTab } from '../types';

const tabs = [
  ['setup', 'Setup'],
  ['run', 'Run'],
  ['review', <>Review<span> &amp; Export</span></>],
  ['takedown', 'Takedown'],
] as const;

interface TopBarProps {
  tab: WorkspaceTab;
  onChangeTab: (tab: WorkspaceTab) => void;
  runs: RunSummary[];
  runId: string | null;
  onSelectRun: (runId: string) => void;
  theme: ThemeMode;
  onToggleTheme: () => void;
}

export function TopBar({
  tab, onChangeTab, runs, runId, onSelectRun, theme, onToggleTheme,
}: TopBarProps) {
  const toggleLabel = theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode';
  const selectedRun = runs.find((run) => run.run_id === runId);

  return (
    <header className="studio-topbar">
      <div className="studio-wordmark">
        <svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">
          {[0, 60, 120, 180, 240, 300].map((angle) => (
            <path key={angle} transform={`rotate(${angle} 8 8)`} d="M1.1 5V4L6.5 0.9 8.85 5Z" />
          ))}
        </svg>
        <span>Kestrel</span>
      </div>
      <nav className="studio-tabs" aria-label="Workspace">
        {tabs.map(([id, label]) => (
          <button
            key={id}
            type="button"
            aria-label={id === 'review' ? 'Review & Export' : undefined}
            aria-current={tab === id ? 'page' : undefined}
            onClick={() => onChangeTab(id)}
          >
            {label}
          </button>
        ))}
      </nav>
      <div className="studio-topbar-tools">
        <div className="studio-run-picker">
          <History size={16} aria-hidden="true" />
          <select
            aria-label="Select run"
            title={selectedRun?.display_label ? formatRunLabel(selectedRun.display_label) : 'Select run'}
            disabled={!runs.length}
            value={runId ?? ''}
            onChange={(event) => onSelectRun(event.target.value)}
          >
            {!runId && <option value="" disabled>{runs.length ? 'Select run' : 'No runs yet'}</option>}
            {runs.map((run) => (
              <option key={run.run_id} value={run.run_id}>{formatRunLabel(run.display_label)}</option>
            ))}
          </select>
          <ChevronDown size={14} aria-hidden="true" />
        </div>
        <button
          type="button"
          className="studio-theme"
          aria-label={toggleLabel}
          title={toggleLabel}
          onClick={onToggleTheme}
        >
          {theme === 'dark' ? <Moon size={16} /> : <Sun size={16} />}
          <span>{theme === 'dark' ? 'Dark' : 'Light'}</span>
        </button>
      </div>
    </header>
  );
}
