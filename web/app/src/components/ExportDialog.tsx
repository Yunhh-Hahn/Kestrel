import { useId, useLayoutEffect, useRef, useState, type FormEvent } from 'react';
import { X } from 'lucide-react';
import { ApiError, exportRun, pickFolder } from '../api';
import type { ExportLinkMode, ExportResponse } from '../types';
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
  const [invalid, setInvalid] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState<ExportResponse | null>(null);
  const [copyStatus, setCopyStatus] = useState('');
  const total = readyCount + (includeReview ? reviewCount : 0);
  const close = () => dialog.ref.current?.close();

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
    if (busy || picking || !total || !directory.trim()) return;
    setError('');
    setBusy(true);
    try {
      setResult(await exportRun(runId, {
        export_dir: directory.trim(),
        link_mode: mode,
        include_needs_review: includeReview,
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
          <p role="status">Created {result.links_created} {result.links_created === 1 ? 'link' : 'links'}.</p>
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
                  if (!event.relatedTarget?.closest('.review-directory-row')) {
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
          <div className="review-export-summary" role="status" aria-atomic="true">
            <strong>{total} {total === 1 ? 'photo' : 'photos'} from the entire run</strong>
            <p>{readyCount} ready{includeReview && ` · ${reviewCount} to review`}</p>
          </div>
          {error && <p role="alert">Export failed. {error}</p>}
          <footer>
            <button type="button" onClick={close}>{busy ? 'Close' : 'Cancel'}</button>
            <button type="submit" className="review-primary" disabled={busy || picking || !total}>
              {busy ? 'Exporting…' : 'Export folders'}
            </button>
          </footer>
        </form>
      )}
    </dialog>
  );
}
