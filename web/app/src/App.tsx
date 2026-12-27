import { useCallback, useEffect, useLayoutEffect, useState } from 'react';
import { CircleAlert } from 'lucide-react';
import { getHealth, listRuns } from './api';
import { TopBar } from './components/TopBar';
import type { HealthResponse, RunSummary, ThemeMode, WorkspaceTab } from './types';
import { ReviewStudio } from './views/ReviewStudio';
import { RunMonitor } from './views/RunMonitor';
import { SetupWizard } from './views/SetupWizard';
import { TakedownMode } from './views/TakedownMode';

export const themeKey = 'kestrel-theme';

function latestCompleted(runs: RunSummary[]) {
  const timestamp = (run: RunSummary) => Date.parse(run.created_at ?? '') || 0;
  return runs.filter((run) => run.status === 'complete' && run.has_manifest)
    .sort((a, b) => timestamp(b) - timestamp(a))[0];
}

export function App() {
  const [theme, setTheme] = useState<ThemeMode>(
    () => document.documentElement.dataset.theme === 'light' ? 'light' : 'dark',
  );
  const [tab, setTab] = useState<WorkspaceTab>('setup');
  const [takedownMounted, setTakedownMounted] = useState(false);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [chosenId, setChosenId] = useState<string | null>(null);
  const [reviewId, setReviewId] = useState<string | null>(null);
  const [healthError, setHealthError] = useState('');
  const [catalogError, setCatalogError] = useState('');
  const [revision, setRevision] = useState(0);
  const [healthRevision, setHealthRevision] = useState(0);
  const refreshHealth = useCallback(() => setHealthRevision((n) => n + 1), []);

  useLayoutEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem(themeKey, theme);
    } catch {
      // The in-memory theme still works when storage is disabled.
    }
  }, [theme]);

  useEffect(() => {
    let current = true;
    getHealth().then((server) => {
      if (!current) return;
      setHealth(server);
      setHealthError(server.ok ? '' : 'The local server is not ready.');
    }).catch(() => {
      if (current) setHealthError('Could not reach the local sorter.');
    });
    return () => { current = false; };
  }, [healthRevision, revision, tab]);

  useEffect(() => {
    let current = true;
    listRuns().then((catalog) => {
      if (!current) return;
      setRuns(catalog);
      setCatalogError('');
    }).catch(() => {
      if (current) setCatalogError('Could not load the run list.');
    });
    return () => { current = false; };
  }, [revision, tab]);

  const activeId = health?.active_run_id ?? runs.find((run) => run.status === 'running')?.run_id;
  // An external process occupies the pipeline but has no run detail or stream.
  const externalPipelineRunning = activeId?.startsWith('external-') ?? false;
  const activeRunId = externalPipelineRunning ? undefined : activeId;
  const chosen = runs.find((run) => run.run_id === chosenId);
  const completed = latestCompleted(runs);
  const runId = tab === 'review'
    ? reviewId ?? completed?.run_id
    : chosenId ?? activeRunId ?? completed?.run_id ?? runs[0]?.run_id;

  // Keep the contact sheet on the same album even if a newer run finishes.
  useEffect(() => {
    if (tab === 'review' && runId) setReviewId(runId);
  }, [tab, runId]);

  useEffect(() => {
    if (!activeId || (!externalPipelineRunning && tab === 'run' && activeId === runId)) return;
    let current = true;
    const timer = window.setInterval(async () => {
      try {
        const server = await getHealth();
        if (current && server.active_run_id !== activeId) setRevision((n) => n + 1);
      } catch {
        if (current) setRevision((n) => n + 1);
      }
    }, 15000);
    return () => {
      current = false;
      window.clearInterval(timer);
    };
  }, [activeId, externalPipelineRunning, runId, tab]);

  function showRun(id: string) {
    setChosenId(id);
    setTab('run');
  }

  function selectRun(id: string) {
    setChosenId(id);
    if (tab === 'review') {
      if (runs.some((run) => run.run_id === id && run.has_manifest)) setReviewId(id);
      else setTab('run');
    }
  }

  function changeTab(next: WorkspaceTab) {
    if (next === tab) return;
    if (next === 'review') setReviewId(chosen?.has_manifest ? chosen.run_id : null);
    if (next === 'takedown') setTakedownMounted(true);
    setTab(next);
  }

  const updateRun = useCallback((id: string, status: RunSummary['status'], hasManifest: boolean) => {
    setChosenId(id);
    setRuns((previous) => previous.map((r) => r.run_id === id
      ? { ...r, status, has_manifest: hasManifest } : r));
    if (status !== 'running') {
      setHealth((previous) => previous?.active_run_id === id ? { ...previous, active_run_id: null } : previous);
    }
  }, []);

  return (
    <div className="studio">
      <TopBar
        tab={tab}
        onChangeTab={changeTab}
        runs={runs}
        runId={runId ?? null}
        onSelectRun={selectRun}
        theme={theme}
        onToggleTheme={() => setTheme(theme === 'dark' ? 'light' : 'dark')}
      />
      {(healthError || catalogError) && (
        <div className="studio-banner" role="alert">
          <CircleAlert size={17} /> {healthError || catalogError}
          <button type="button" onClick={() => setRevision((n) => n + 1)}>Retry</button>
        </div>
      )}
      <div className="setup-scroll" hidden={tab !== 'setup'}>
        <SetupWizard
          health={health}
          onRefreshHealth={refreshHealth}
          activeRunId={activeRunId}
          externalPipelineRunning={externalPipelineRunning}
          onShowRun={showRun}
          onLaunch={(run) => {
            setRuns((previous) => [run, ...previous.filter((r) => r.run_id !== run.run_id)]);
            showRun(run.run_id);
          }}
        />
      </div>
      {tab === 'run' && (
        <RunMonitor
          key={runId}
          runId={runId ?? null}
          onJumpToSetup={() => setTab('setup')}
          onUpdate={updateRun}
          onReview={(id) => {
            setChosenId(id);
            setReviewId(id);
            setTab('review');
          }}
        />
      )}
      {tab === 'review' && (
        <ReviewStudio
          runId={runId ?? null}
          onJumpToSetup={() => setTab('setup')}
        />
      )}
      <div className="setup-scroll" hidden={tab !== 'takedown'}>
        {takedownMounted && <TakedownMode
          runs={runs}
          activeRunId={runId ?? null}
          onRunUpdated={() => setRevision((n) => n + 1)}
        />}
      </div>
    </div>
  );
}
