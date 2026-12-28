import { useEffect, useRef, useState } from 'react';
import { Check, CircleAlert } from 'lucide-react';
import { cancelRun, getRun, subscribeRunStream } from '../api';
import { errorMessage, formatRunLabel } from '../format';
import type { RunDetail, StageState } from '../types';

interface RunMonitorProps {
  runId: string | null;
  onJumpToSetup: () => void;
  onUpdate: (id: string, status: RunDetail['status'], hasManifest: boolean) => void;
  onReview: (id: string) => void;
}

const stageLabels = ['Scan photos and text', 'Sponsor matching', 'Scoring & grouping', 'Ready to export'];
const statuses = {
  idle: 'Idle', running: 'Running', complete: 'Complete', failed: 'Failed', cancelled: 'Cancelled',
};

function stageIndex({ stage }: StageState) {
  const name = stage.toLowerCase().replace(/[ _-]/g, '');
  if (name.startsWith('stage1')) return 0;
  if (name.startsWith('export')) return 3;
  if (name.startsWith('stage3') || name.includes('fusion')) return 2;
  if (name.startsWith('stage2') || name.includes('attribution')) return 1;
  // The CLI records evidence, ranking, queue and boundary as separate steps.
  return 0;
}

function stageStatus(run: RunDetail, index: number) {
  const steps = run.stages.filter((stage) => stageIndex(stage) === index);
  const interrupted = run.status === 'cancelled' || run.status === 'failed';
  const failed = steps.some(({ status }) => status === 'failed_or_interrupted' || status === 'failed');
  if (failed || (interrupted && steps.some((step) => step.status === 'running'))) {
    return run.status === 'cancelled' ? 'Cancelled' : 'Failed';
  }
  if (steps.some((step) => step.status === 'running')) return 'Running';
  if (steps.length) {
    return steps.every((step) => step.status === 'complete') ? 'Complete' : 'Pending';
  }
  // Fusion may run inside attribution. A manifest makes export available, not complete.
  if (run.status === 'complete' && run.has_manifest && index === 3) return 'Ready in review';
  if (run.status === 'complete') {
    const nestedFusion = index === 2 && run.has_manifest
      && run.stages.some((step) => stageIndex(step) === 1 && step.status === 'complete');
    return nestedFusion ? 'Complete' : 'No record';
  }
  return interrupted ? 'Not run' : 'Pending';
}

function Stepper({ run }: { run: RunDetail }) {
  return (
    <ol className="run-steps" aria-label="Pipeline stages">
      {stageLabels.map((label, i) => {
        const status = stageStatus(run, i);
        return (
          <li key={label} data-status={status} aria-current={status === 'Running' ? 'step' : undefined}>
            <span className="run-step-number" aria-hidden="true">
              {status === 'Complete' ? <Check size={17} /> : i + 1}
            </span>
            <div>{label}<span className="studio-hint">{status}</span></div>
          </li>
        );
      })}
    </ol>
  );
}

function duration(seconds: number) {
  const total = Math.max(0, Math.floor(seconds));
  return [Math.floor(total / 3600), Math.floor(total / 60) % 60, total % 60]
    .map((value) => String(value).padStart(2, '0')).join(':');
}

function Elapsed({ run }: { run: RunDetail }) {
  const [now, setNow] = useState(Date.now);
  const start = Date.parse(run.created_at ?? '');
  const live = run.status === 'running' && Number.isFinite(start);
  useEffect(() => {
    if (!live) return;
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [live]);

  const timed = run.stages.filter((stage) => stage.seconds != null);
  const seconds = timed.reduce((sum, stage) => sum + (stage.seconds ?? 0), 0);
  return (
    <div className="run-elapsed">
      Elapsed
      <span role="timer">{live ? duration((now - start) / 1000) : timed.length ? duration(seconds) : 'Unavailable'}</span>
    </div>
  );
}

function LogViewer({ text }: { text: string }) {
  const [follow, setFollow] = useState(true);
  const log = useRef<HTMLPreElement>(null);
  useEffect(() => {
    if (follow && log.current) log.current.scrollTop = log.current.scrollHeight;
  }, [text, follow]);

  return (
    <section className="run-logs">
      <div className="run-row">
        <h2 id="log-title">Run log</h2>
        <label htmlFor="follow-log">
          <input id="follow-log" type="checkbox" checked={follow} onChange={(e) => setFollow(e.target.checked)} />
          Auto-scroll
        </label>
      </div>
      <pre ref={log} tabIndex={0} role="log" aria-labelledby="log-title" aria-live="off">
        {text || 'No log output yet.'}
      </pre>
    </section>
  );
}

export function RunMonitor({ runId, onJumpToSetup, onUpdate, onReview }: RunMonitorProps) {
  const [run, setRun] = useState<RunDetail>();
  const revision = useRef(0);
  const [attempt, setAttempt] = useState(0);
  const [streamError, setStreamError] = useState('');
  const [cancelling, setCancelling] = useState(false);
  const [cancelError, setCancelError] = useState('');

  useEffect(() => {
    if (!runId) return;
    let current = true;
    const request = ++revision.current;
    setStreamError('');
    getRun(runId).then((detail) => {
      if (current && request === revision.current) setRun(detail);
    }).catch((error) => {
      if (current && request === revision.current) setStreamError('Could not load this run. ' + error.message);
    });
    return () => { current = false; };
  }, [runId, attempt]);

  const status = run?.status;
  const hasManifest = run?.has_manifest;
  useEffect(() => {
    if (runId && status && hasManifest !== undefined) onUpdate(runId, status, hasManifest);
  }, [runId, status, hasManifest, onUpdate]);

  useEffect(() => {
    if (!runId || status !== 'running') return;
    let live = true;
    const source = subscribeRunStream(runId, (event) => {
      if (!live) return;
      revision.current++;
      setStreamError('');
      // Each event contains the current tail, including lines seen in earlier events.
      setRun((prev) => prev?.status === 'running' ? { ...prev, ...event } : prev);
      if (event.status !== 'running') source.close();
    }, () => {
      if (live) setStreamError('Live updates paused. Check the local connection or retry.');
    });
    return () => { live = false; source.close(); };
  }, [runId, status, attempt]);

  async function cancel() {
    if (!runId || cancelling) return;
    setCancelling(true);
    setCancelError('');
    try {
      const cancelled = await cancelRun(runId);
      revision.current++;
      setRun(cancelled);
      setStreamError('');
    } catch (reason) {
      setCancelError(errorMessage(reason, 'Could not cancel this run.'));
    } finally {
      setCancelling(false);
    }
  }

  return (
    <main className="run-monitor">
      <div className="run-workspace">
        {streamError && (
          <div className="studio-banner" role="alert">
            <CircleAlert size={17} />{streamError}
            <button type="button" onClick={() => setAttempt((value) => value + 1)}>Retry</button>
          </div>
        )}
        {!runId ? (
          <div className="run-empty">
            <h1>No run selected</h1>
            <p className="studio-hint">Choose a run above or set up an album to get started.</p>
            <button type="button" className="studio-primary" onClick={onJumpToSetup}>Go to setup</button>
          </div>
        ) : !run ? (
          !streamError && <p role="status">Loading run…</p>
        ) : (
          <>
            <div className="run-row">
              <div>
                <h1>{formatRunLabel(run.display_label || run.event)}</h1>
                {run.album_dir && <p className="studio-hint studio-path">{run.album_dir}</p>}
              </div>
              <div className="run-actions">
                {run.status === 'running' && (
                  <button type="button" disabled={cancelling} onClick={cancel}>
                    {cancelling ? 'Cancelling…' : 'Cancel run'}
                  </button>
                )}
                {run.has_manifest && (
                  <button type="button" className="studio-primary" onClick={() => onReview(runId)}>
                    Open in review
                  </button>
                )}
              </div>
            </div>
            <div className="run-row run-metrics">
              <span role="status" data-running={run.status === 'running'}>{statuses[run.status]}</span>
              <Elapsed run={run} />
            </div>
            {(cancelError || run.error) && <p className="studio-error" role="alert">{cancelError || run.error}</p>}
            <Stepper run={run} />
            <LogViewer text={run.log_tail} />
          </>
        )}
      </div>
    </main>
  );
}
