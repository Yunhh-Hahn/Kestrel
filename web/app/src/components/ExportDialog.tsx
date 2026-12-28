import { useEffect, useId, useLayoutEffect, useRef, useState, type FormEvent } from 'react';
import { Check, Copy, X } from 'lucide-react';
import { ApiError, coverageCsvUrl, exportRun, getExportReadiness, pickFolder } from '../api';
import { copyText, errorMessage, formatNumber, formatPhotoCount } from '../format';
import type { ExportLinkMode, ExportReadiness, ExportResponse } from '../types';
import { useReviewDialog } from '../hooks/useReviewDialog';
import { LinkModeField } from './LinkModeField';

interface ExportDialogProps {
  runId: string;
  onDismiss: () => void;
}

function suggestedExportName(directory: string, runId: string) {
  const name = directory.trim().replace(/\/+$/, '').split('/').pop()?.trim();
  if (name && name !== '.' && name !== '..' && name !== '~') return name;
  const slug = runId.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
  return 'sponsor-export-' + (slug || 'run');
}

function SponsorCoverage({ run_id: runId, coverage, missing_count: missingCount }: ExportReadiness) {
  return (
    <section className="review-coverage">
      <div className="review-coverage-heading">
        <h3>Sponsor coverage</h3>
        <a href={coverageCsvUrl(runId)} download>Download CSV</a>
      </div>
      <details>
        <summary>
          {formatNumber(coverage.length)} {coverage.length === 1 ? 'sponsor' : 'sponsors'}
          {missingCount > 0 ? `, ${formatNumber(missingCount)} missing coverage` : ' covered'}
        </summary>
        <div className="review-coverage-table">
          <table aria-label="Sponsor coverage">
            <thead>
              <tr>
                <th scope="col">Sponsor</th>
                <th scope="col">Ready</th>
                <th scope="col">Pending</th>
                <th scope="col">Status</th>
              </tr>
            </thead>
            <tbody>
              {coverage.map(row => (
                <tr key={row.sponsor}>
                  <th scope="row">{row.sponsor}</th>
                  <td>{formatNumber(row.approved)}</td>
                  <td>{formatNumber(row.pending)}</td>
                  <td>{row.missing ? <strong>Missing</strong> : 'Covered'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </section>
  );
}

export function ExportDialog({
  runId, onDismiss,
}: ExportDialogProps) {
  const { props, close } = useReviewDialog(onDismiss);
  const id = useId();
  const path = useRef<HTMLInputElement>(null);
  const target = useRef<HTMLInputElement>(null);
  const nameStart = useRef<number | null>(null);
  const [directory, setDirectory] = useState('');
  const [picking, setPicking] = useState(false);
  const [pickerError, setPickerError] = useState('');
  const [mode, setMode] = useState<ExportLinkMode>('clone');
  const [includeReview, setIncludeReview] = useState(false);
  const [readiness, setReadiness] = useState<ExportReadiness | null>();
  const [holdUnresolved, setHoldUnresolved] = useState(true);
  const [ignoreUnreadable, setIgnoreUnreadable] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [checkError, setCheckError] = useState('');
  const [invalid, setInvalid] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState<ExportResponse | null>(null);
  const [copyStatus, setCopyStatus] = useState('');
  const checking = readiness === undefined;
  const privacy = readiness?.privacy;
  const showPrivacy = privacy && (privacy.sessions > 0 || privacy.confirmed_excluded > 0 || privacy.unreadable_sessions > 0);
  const hasUnreadable = !!readiness && readiness.privacy.unreadable_sessions > 0;
  const blocked = !readiness || readiness.run_id !== runId || (hasUnreadable && !ignoreUnreadable);
  const readyCount = readiness ? readiness.ready_count - (holdUnresolved ? readiness.held_ready : 0) : 0;
  const reviewCount = readiness ? readiness.review_count - (holdUnresolved ? readiness.held_review : 0) : 0;
  const total = readyCount + (includeReview ? reviewCount : 0);

  useEffect(() => {
    let ignore = false;
    setCheckError('');
    setIgnoreUnreadable(false);
    setReadiness(undefined);
    getExportReadiness(runId).then(data => {
      if (ignore) return;
      if (data?.run_id !== runId || !Array.isArray(data.coverage)
        || !Array.isArray(data.privacy?.applied_excluded_photo_ids)
        || !Array.isArray(data.privacy.flagged_unapplied_photo_ids)
        || ![data.ready_count, data.review_count, data.held_ready, data.held_review, data.missing_count,
          data.privacy.sessions, data.privacy.confirmed_excluded, data.privacy.unreadable_sessions,
          data.privacy.unresolved_candidates, data.privacy.unprocessed_people].every(Number.isInteger)) {
        setCheckError('The sorter returned incomplete export checks. Export is blocked.');
        setReadiness(null);
        return;
      }
      setHoldUnresolved(true);
      setReadiness(data);
    }).catch(reason => {
      if (ignore) return;
      setCheckError(reason instanceof ApiError ? reason.message : 'Could not verify export readiness.');
      setReadiness(null);
    });
    return () => { ignore = true; };
  }, [runId, attempt]);

  // Select just the new folder name once the controlled input has its full path.
  useLayoutEffect(() => {
    const input = target.current;
    if (!input || picking || nameStart.current === null) return;
    input.focus();
    input.setSelectionRange(nameStart.current, directory.length);
    input.scrollLeft = input.scrollWidth;
    nameStart.current = null;
  }, [directory, picking]);

  async function chooseFolder() {
    if (busy || picking) return;
    setPicking(true);
    setPickerError('');
    setInvalid(false);
    try {
      const { cancelled, path: parent } = await pickFolder('Select parent folder for export');
      if (cancelled || !parent) return;
      const prefix = parent.replace(/\/+$/, '') + '/';
      nameStart.current = prefix.length;
      setDirectory(prefix + suggestedExportName(directory, runId));
      setError('');
    } catch (reason) {
      setPickerError(reason instanceof ApiError && reason.status === 501
        ? 'The folder picker is unavailable on this system. Enter the path manually.'
        : 'Could not open the folder picker. Try again or enter the path manually.');
    } finally {
      setPicking(false);
    }
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy || picking || blocked || !total || !directory.trim()) return;
    setError('');
    setBusy(true);
    try {
      setResult(await exportRun(runId, {
        export_dir: directory.trim(),
        link_mode: mode,
        include_needs_review: includeReview,
        hold_unresolved_takedowns: holdUnresolved,
        ignore_unreadable_sessions: ignoreUnreadable,
      }));
    } catch (reason) {
      if (reason instanceof ApiError && reason.status === 409) {
        setReadiness(null);
        setCheckError(reason.message);
      } else {
        setError(errorMessage(reason, 'Check the destination and try again.'));
      }
    } finally {
      setBusy(false);
    }
  }

  async function copyPath() {
    if (!result) return;
    const ok = await copyText(result.export_dir);
    if (ok) {
      setCopyStatus('Copied.');
    } else {
      path.current?.focus();
      path.current?.select();
      setCopyStatus('Copy the selected path with your keyboard.');
    }
  }

  return (
    <dialog {...props} className="review-dialog review-export" aria-labelledby={id}>
      <header>
        <h2 id={id}>{result ? 'Export complete' : 'Export folders'}</h2>
        <button type="button" onClick={close} aria-label="Close export">
          <X size={18} aria-hidden="true" />
        </button>
      </header>
      {result ? (
        <div className="review-export-body">
          <div role="status">
            <p>Created {formatNumber(result.links_created)} {result.links_created === 1 ? 'link' : 'links'}.</p>
            {result.held_unresolved != null && result.held_unresolved > 0 && (
              <p>Held back {formatNumber(result.held_unresolved)} unresolved opt-out {result.held_unresolved === 1 ? 'photo' : 'photos'}.</p>
            )}
          </div>
          <div className="review-field">
            <label htmlFor={id + '-path'}>Export path</label>
            <input ref={path} id={id + '-path'} readOnly value={result.export_dir}
              onFocus={event => event.currentTarget.select()} />
          </div>
          {copyStatus && <p role="status">{copyStatus}</p>}
          <footer>
            <button type="button" onClick={copyPath} autoFocus>
              {copyStatus === 'Copied.' ? <Check size={15} aria-hidden="true" /> : <Copy size={15} aria-hidden="true" />}
              {copyStatus === 'Copied.' ? 'Copied' : 'Copy path'}
            </button>
            <button type="button" className="review-primary" onClick={close}>Done</button>
          </footer>
        </div>
      ) : (
        <form className="review-export-body" onSubmit={submit} onChange={() => setError('')}
          onKeyDown={event => {
            if (event.key === 'Enter' && (event.nativeEvent.isComposing || event.keyCode === 229)) {
              event.preventDefault();
            }
          }}>
          <div className="review-field">
            <label htmlFor={id + '-dir'}>Target directory</label>
            <span id={id + '-hint'}>Choose a parent folder or enter the full path for a new folder.</span>
            <div className="review-directory-row">
              <input ref={target} id={id + '-dir'} type="text" name="export_dir" data-initial-focus required pattern=".*\S.*"
                value={directory} disabled={busy || picking} autoComplete="off" spellCheck={false}
                aria-invalid={invalid}
                aria-describedby={id + '-hint' + (invalid ? ' ' + id + '-invalid' : '')}
                onChange={event => {
                  setDirectory(event.target.value);
                  setInvalid(false);
                  setPickerError('');
                }}
                onBlur={event => {
                  // Don't shift the readiness controls when the untouched field loses focus.
                  if (directory && !event.relatedTarget?.closest('.review-directory-row')) {
                    setInvalid(!event.target.validity.valid);
                  }
                }}
                onInvalid={() => setInvalid(true)} />
              <button type="button" onClick={chooseFolder} disabled={busy} aria-disabled={picking || undefined}
                aria-describedby={pickerError ? id + '-picker-error' : id + '-hint'}>
                {picking ? 'Choosing…' : 'Choose folder…'}
              </button>
            </div>
            {pickerError && <p id={id + '-picker-error'} role="alert">{pickerError}</p>}
            {invalid && <p id={id + '-invalid'} role="alert">Enter a folder path.</p>}
          </div>
          <LinkModeField value={mode} disabled={busy} onChange={setMode} />
          <label>
            <input type="checkbox" checked={includeReview} disabled={busy}
              onChange={event => setIncludeReview(event.target.checked)} />
            Include photos still to review{readiness != null && ` (${formatNumber(reviewCount)})`}
          </label>
          <div className="review-export-checks">
            {checking && <p role="status">Checking export readiness…</p>}
            {!checking && blocked && (
              <div role="alert">
                <p>{checkError || 'Privacy coverage is incomplete. Resolve unreadable takedown sessions or override below.'}</p>
                {hasUnreadable && (
                  <label>
                    <input type="checkbox" checked={ignoreUnreadable} disabled={busy}
                      onChange={event => setIgnoreUnreadable(event.target.checked)} />
                    Ignore unreadable takedown sessions and export anyway
                  </label>
                )}
                <button type="button" onClick={() => setAttempt(n => n + 1)}>Retry checks</button>
              </div>
            )}
            {readiness && <SponsorCoverage {...readiness} />}
            {showPrivacy && (
              <section className="review-export-privacy">
                <h3>Privacy check</h3>
                <dl>
                  <dt>Applied exclusions</dt><dd>{formatNumber(privacy.applied_excluded_photo_ids.length)}</dd>
                  <dt>Flagged and held automatically</dt><dd>{formatNumber(privacy.flagged_unapplied_photo_ids.length)}</dd>
                  <dt>Unreadable sessions</dt><dd>{formatNumber(privacy.unreadable_sessions)}</dd>
                  <dt>Unresolved candidates</dt><dd>{formatNumber(privacy.unresolved_candidates)}</dd>
                  <dt>Unprocessed people</dt><dd>{formatNumber(privacy.unprocessed_people)}</dd>
                </dl>
                <label>
                  <input type="checkbox" checked={holdUnresolved} disabled={busy}
                    onChange={event => setHoldUnresolved(event.target.checked)} />
                  Hold unresolved opt-out matches
                </label>
              </section>
            )}
            <div className="review-export-actions">
              {readiness && (
                <div className="review-export-summary" role="status" aria-atomic="true">
                  <strong>{formatPhotoCount(total)} from the entire run</strong>
                  <p>{formatNumber(readyCount)} ready{includeReview && `, ${formatNumber(reviewCount)} to review`}</p>
                </div>
              )}
              {error && <p role="alert">Export failed. {error}</p>}
              <footer>
                <button type="button" onClick={close}>{busy ? 'Close' : 'Cancel'}</button>
                <button type="submit" className="review-primary" disabled={busy || picking || blocked || !total}>
                  {busy ? 'Exporting…' : 'Export folders'}
                </button>
              </footer>
            </div>
          </div>
        </form>
      )}
    </dialog>
  );
}
