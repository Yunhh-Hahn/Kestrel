import { useEffect, useId, useLayoutEffect, useRef, useState, type FormEvent } from 'react';
import { X } from 'lucide-react';
import { ApiError, coverageCsvUrl, exportRun, getExportReadiness, pickFolder } from '../api';
import type { ExportLinkMode, ExportReadiness, ExportResponse } from '../types';
import { useReviewDialog } from './LoupeDialog';

interface ExportDialogProps {
  runId: string;
  readyCount: number;
  reviewCount: number;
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
          {coverage.length} sponsors{missingCount > 0 ? ` · ${missingCount} missing coverage` : ' ready'}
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
                  <td>{row.approved}</td>
                  <td>{row.pending}</td>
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
  runId, readyCount, reviewCount, onDismiss,
}: ExportDialogProps) {
  const dialog = useReviewDialog(onDismiss);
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
  const [holdUnresolved, setHoldUnresolved] = useState(false);
  const [invalid, setInvalid] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState<ExportResponse | null>(null);
  const [copyStatus, setCopyStatus] = useState('');
  const checking = readiness === undefined;
  const privacy = readiness?.privacy;
  const showPrivacy = privacy && (
    privacy.sessions > 0 || privacy.unresolved_candidates > 0 || privacy.unprocessed_people > 0
  );
  const total = readyCount + (includeReview ? reviewCount : 0);
  const close = () => dialog.ref.current?.close();

  useEffect(() => {
    let ignore = false;
    setReadiness(undefined);
    getExportReadiness(runId).then(data => {
      if (ignore) return;
      setHoldUnresolved(data.privacy.unresolved_candidates > 0);
      setReadiness(data);
    }).catch(() => {
      // Older servers can still export without readiness data.
      if (!ignore) setReadiness(null);
    });
    return () => { ignore = true; };
  }, [runId]);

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
    if (busy || picking || checking || !total || !directory.trim()) return;
    setError('');
    setBusy(true);
    try {
      setResult(await exportRun(runId, {
        export_dir: directory.trim(),
        link_mode: mode,
        include_needs_review: includeReview,
        hold_unresolved_takedowns: readiness ? holdUnresolved : undefined,
      }));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Check the destination and try again.');
    } finally {
      setBusy(false);
    }
  }

  async function copyPath() {
    if (!result) return;
    try {
      await navigator.clipboard.writeText(result.export_dir);
      setCopyStatus('Path copied.');
    } catch {
      path.current?.focus();
      path.current?.select();
      setCopyStatus('Copy the selected path with your keyboard.');
    }
  }

  return (
    <dialog {...dialog} closedby="any" className="review-dialog review-export" aria-labelledby={id}>
      <header>
        <h2 id={id}>{result ? 'Export complete' : 'Export folders'}</h2>
        <button type="button" onClick={close} aria-label="Close export">
          <X size={18} aria-hidden="true" />
        </button>
      </header>
      {result ? (
        <div className="review-export-body">
          <div role="status">
            <p>Created {result.links_created} {result.links_created === 1 ? 'link' : 'links'}.</p>
            {(result.held_unresolved ?? 0) > 0 && (
              <p>Held back {result.held_unresolved} unresolved opt-out {result.held_unresolved === 1 ? 'photo' : 'photos'}.</p>
            )}
          </div>
          <div className="review-field">
            <label htmlFor={id + '-path'}>Export path</label>
            <input ref={path} id={id + '-path'} readOnly value={result.export_dir}
              onFocus={event => event.currentTarget.select()} />
          </div>
          {copyStatus && <p role="status">{copyStatus}</p>}
          <footer>
            <button type="button" onClick={copyPath} autoFocus>Copy path</button>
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
                {picking ? 'Choosing...' : 'Choose folder...'}
              </button>
            </div>
            {pickerError && <p id={id + '-picker-error'} role="alert">{pickerError}</p>}
            {invalid && <p id={id + '-invalid'} role="alert">Enter a folder path.</p>}
          </div>
          <fieldset disabled={busy}>
            <legend>Link mode</legend>
            <label>
              <input type="radio" name="link_mode" value="clone" checked={mode === 'clone'}
                onChange={() => setMode('clone')} />
              APFS Clone
            </label>
            <label>
              <input type="radio" name="link_mode" value="symlink" checked={mode === 'symlink'}
                onChange={() => setMode('symlink')} />
              Symlink
            </label>
          </fieldset>
          <label>
            <input type="checkbox" checked={includeReview} disabled={busy}
              onChange={event => setIncludeReview(event.target.checked)} />
            Include photos still to review ({reviewCount})
          </label>
          {readiness && <SponsorCoverage {...readiness} />}
          {showPrivacy && (
            <section className="review-export-privacy">
              <h3>Privacy check</h3>
              <dl>
                <dt>Confirmed exclusions</dt><dd>{privacy.confirmed_excluded}</dd>
                <dt>Unresolved candidates</dt><dd>{privacy.unresolved_candidates}</dd>
                <dt>Unprocessed people</dt><dd>{privacy.unprocessed_people}</dd>
              </dl>
              <label>
                <input type="checkbox" checked={holdUnresolved} disabled={busy}
                  onChange={event => setHoldUnresolved(event.target.checked)} />
                Hold unresolved opt-out matches
              </label>
            </section>
          )}
          <div className="review-export-summary" role="status" aria-atomic="true">
            <strong>{total} {total === 1 ? 'photo' : 'photos'} from the entire run</strong>
            <p>{readyCount} ready{includeReview && ` · ${reviewCount} to review`}</p>
          </div>
          {error && <p role="alert">Export failed. {error}</p>}
          <footer>
            <button type="button" onClick={close}>{busy ? 'Close' : 'Cancel'}</button>
            <button type="submit" className="review-primary" disabled={busy || picking || checking || !total}>
              {busy ? 'Exporting…' : checking ? 'Checking…' : 'Export folders'}
            </button>
          </footer>
        </form>
      )}
    </dialog>
  );
}
