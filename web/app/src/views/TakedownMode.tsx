import {
  memo, useCallback, useEffect, useId, useLayoutEffect, useMemo, useRef, useState,
  type FormEvent, type KeyboardEvent, type PointerEvent,
} from 'react';
import { Check, ChevronLeft, ChevronRight, Upload, X } from 'lucide-react';
import {
  ApiError, applyTakedownAction, applyTakedownBatchAction, clearTakedownCache, createTakedownSession,
  deleteTakedownReference, deleteTakedownSession, getTakedownSession, listTakedownSessions,
  pickFolder, restoreTakedownQuarantine, saveTakedownBatchDecisions,
  saveTakedownDecision, startTakedownScan, toggleTakedownFace, uploadTakedownReferences,
} from '../api';
import { useReviewDialog } from '../components/LoupeDialog';
import type {
  ExportLinkMode, TakedownActionMode, TakedownApplyResponse, TakedownDecision, TakedownFace,
  TakedownMatch, TakedownModeProps, TakedownRestoreQuarantineResponse, TakedownSession, TakedownSourceKind,
} from '../types';
import '../styles/takedown.css';

const queues = { pending: 'To check', flagged: 'Flagged', dismissed: 'Not them' };
const queueKeys = Object.keys(queues) as TakedownDecision[];
const number = new Intl.NumberFormat('en-US');
const similarity = (photo: TakedownMatch) => Math.round(photo.similarity * 100) + '%';
type Decision = Exclude<TakedownDecision, 'pending'>;
type Job = 'upload' | 'edit' | 'scan' | 'save' | 'cache' | 'reload' | 'add' | 'remove';
type Operation = (id: string) => Promise<TakedownSession>;
type Decide = (photo: TakedownMatch, decision: Decision) => void;

function message(reason: unknown) {
  return reason instanceof Error ? reason.message : 'Something went wrong. Please try again.';
}

function selectedFaces(session: TakedownSession | null) {
  return session?.references.flatMap(ref => ref.faces.filter(face => face.selected)) ?? [];
}

interface PersonDraft {
  label: string;
  source: TakedownSourceKind;
  album: string;
  runId: string;
  tab: TakedownDecision;
  threshold: number;
  showFaceBox: boolean;
  previews: Map<string, File>;
  uploadError: string;
}

function initialDraft(session?: TakedownSession | null): PersonDraft {
  return {
    label: session?.person_label ?? '',
    source: session?.source_kind ?? 'album',
    album: session?.album_dir ?? '',
    runId: session?.run_id ?? '',
    tab: 'pending', threshold: 32, showFaceBox: true,
    previews: new Map(), uploadError: '',
  };
}

type ChangeDraft = (changes: Partial<PersonDraft>, id?: string) => void;

export function TakedownMode({ runs, activeRunId, onRunUpdated }: TakedownModeProps) {
  const [sessions, setSessions] = useState<TakedownSession[]>([]);
  const [selectedId, setSelectedId] = useState('');
  const [drafts, setDrafts] = useState<Record<string, PersonDraft>>({});
  const [job, setJob] = useState<Job | null>('reload');
  const [error, setError] = useState('');
  const [unverified, setUnverified] = useState(false);
  const [cacheNote, setCacheNote] = useState('');
  const [restoring, setRestoring] = useState(false);
  const session = sessions.find(s => s.session_id === selectedId) ?? sessions[0] ?? null;
  const id = session?.session_id ?? '';
  const draft = drafts[id] ?? initialDraft(session);
  const eligible = runs.filter(run => run.has_manifest);
  const runId = draft.runId || eligible.find(run => run.run_id === activeRunId)?.run_id || eligible[0]?.run_id || '';
  const scanning = sessions.some(s => s.status === 'scanning');
  const locked = !!job || unverified;
  const busy = locked || session?.status === 'scanning';

  const peopleWithFlags = useMemo(() => sessions.filter(s => s.counts.flagged > 0), [sessions]);
  const totalFlaggedUnique = useMemo(() => {
    const ids = new Set<string>();
    for (const person of peopleWithFlags) {
      for (const photo of person.matches) {
        if (photo.decision === 'flagged') ids.add(photo.photo_id);
      }
    }
    return ids.size;
  }, [peopleWithFlags]);

  const reload = useCallback(async (signal?: AbortSignal) => {
    setJob('reload');
    try {
      const people = await listTakedownSessions();
      if (signal?.aborted) return;
      // The server lists sessions by modification time. Keep the queue stable
      // when refreshing file availability after a move or restore.
      const ids = new Set(people.map(person => person.session_id));
      setSessions(previous => {
        const fresh = new Map(people.map(person => [person.session_id, person]));
        const ordered: TakedownSession[] = [];
        for (const person of previous) {
          const next = fresh.get(person.session_id);
          if (next) ordered.push(next);
          fresh.delete(person.session_id);
        }
        return [...ordered, ...fresh.values()];
      });
      setSelectedId(previous => ids.has(previous) ? previous : people[0]?.session_id ?? '');
      setDrafts(previous => Object.fromEntries(Object.entries(previous).filter(([key]) => !key || ids.has(key))));
      setError('');
      setUnverified(false);
    } catch (reason) {
      if (signal?.aborted) return;
      setError('Could not refresh the people queue. ' + message(reason));
      setUnverified(true);
    } finally {
      if (!signal?.aborted) setJob(null);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void reload(controller.signal);
    return () => controller.abort();
  }, [reload]);

  // Polling and writes can finish after a person switch. Merge by session ID
  // and keep unsaved form fields separate from server snapshots.
  const replaceSession = useCallback((next: TakedownSession) => {
    setSessions(people => people.map(person => person.session_id === next.session_id ? next : person));
  }, []);

  function changeDraft(changes: Partial<PersonDraft>, personId = id) {
    setDrafts(previous => ({
      ...previous, [personId]: { ...(previous[personId] ?? draft), ...changes },
    }));
  }

  function append(person: TakedownSession, fields: PersonDraft) {
    setSessions(people => [...people, person]);
    setDrafts(previous => {
      const next = { ...previous, [person.session_id]: fields };
      delete next[''];
      return next;
    });
    setSelectedId(person.session_id);
  }

  async function addPerson() {
    if (locked) return;
    setJob('add');
    setError('');
    try {
      const person = await createTakedownSession('Person ' + (sessions.length + 1));
      append(person, { ...initialDraft(person), source: draft.source, album: draft.album, runId });
    } catch (reason) {
      setError('Could not add a person. ' + message(reason));
    } finally {
      setJob(null);
    }
  }

  async function removePerson(personId: string) {
    if (locked) return;
    setJob('remove');
    setError('');
    try {
      const { deleted } = await deleteTakedownSession(personId);
      if (!deleted) throw new Error('The session was not removed.');
      setSessions(people => people.filter(person => person.session_id !== personId));
      const fallback = sessions.find(person => person.session_id !== personId);
      setSelectedId(current => current === personId ? fallback?.session_id ?? '' : current);
      setDrafts(previous => {
        const next = { ...previous };
        delete next[personId];
        return next;
      });
    } catch (reason) {
      setError('Could not remove the person. ' + message(reason));
      if (!(reason instanceof ApiError)) setUnverified(true);
    } finally {
      setJob(null);
    }
  }

  async function update(kind: Job, operation: Operation) {
    if (busy) return;
    setJob(kind);
    setError('');
    setCacheNote('');
    let current = session;
    try {
      if (!current) {
        current = await createTakedownSession(draft.label.trim() || undefined);
        append(current, draft);
      }
      const next = await operation(current.session_id);
      replaceSession(next);
      if (kind === 'scan') changeDraft({ tab: 'pending' }, next.session_id);
    } catch (reason) {
      setError(message(reason));
      if (current && !(reason instanceof ApiError && reason.status < 500)) {
        try {
          replaceSession(await getTakedownSession(current.session_id));
          setError(message(reason) + ' The session has been reloaded. Check your changes.');
        } catch {
          setUnverified(true);
        }
      }
    } finally {
      setJob(null);
    }
  }

  async function clearCache() {
    if (locked || scanning) return;
    setJob('cache');
    setError('');
    setCacheNote('');
    try {
      const { cleared } = await clearTakedownCache();
      setCacheNote('Cleared ' + number.format(cleared) + (cleared === 1 ? ' cache entry.' : ' cache entries.'));
    } catch (reason) {
      setError(message(reason));
    } finally {
      setJob(null);
    }
  }

  const notice = (error || unverified || session?.error) && (
    <div className="td-notice" role="alert">
      <span>{error || session?.error || 'Reload the people queue before continuing.'}</span>
      {unverified && (
        <button type="button" disabled={!!job} onClick={() => reload()}>Reload</button>
      )}
    </div>
  );

  return (
    <div className="td-mode">
      <aside className="td-rail" aria-label="Photo search">
        <section className="td-people">
          <div className="td-line">
            <h2>People</h2>
            <button type="button" className="td-quiet-button" disabled={locked} onClick={addPerson}>
              + Add person
            </button>
          </div>
          {sessions.length > 0 && (
            <ul className="td-queue">
              {sessions.map((person, i) => (
                <PersonRow key={person.session_id} person={person} selected={person.session_id === id}
                  label={(drafts[person.session_id]?.label ?? person.person_label).trim() || 'Person ' + (i + 1)}
                  locked={locked} onSelect={setSelectedId} onRemove={removePerson} onRefresh={replaceSession} />
              ))}
            </ul>
          )}
        </section>
        <SearchFields key={id} runs={eligible} runId={runId} session={session} busy={busy}
          scanning={scanning} job={job} update={update} draft={draft} changeDraft={changeDraft} />
        <footer>
          <div className="td-utilities">
            <button type="button" className="td-quiet-button" disabled={locked || scanning} onClick={clearCache}>
              {job === 'cache' ? 'Clearing...' : 'Clear face cache'}
            </button>
            <button type="button" className="td-quiet-button" disabled={!!job || scanning} aria-haspopup="dialog"
              onClick={event => { event.currentTarget.focus(); setRestoring(true); }}>
              Restore quarantine...
            </button>
          </div>
          {cacheNote && <p className="td-quiet" role="status">{cacheNote}</p>}
        </footer>
      </aside>
      <Results session={session} busy={busy} notice={notice} draft={draft} changeDraft={changeDraft}
        peopleWithFlags={peopleWithFlags} totalFlaggedUnique={totalFlaggedUnique}
        onDecide={(photo, decision) => {
          if (photo.decision !== decision) {
            void update('save', key => saveTakedownDecision(key, photo.photo_id, decision));
          }
        }}
        onBatch={ids => update('save', key => saveTakedownBatchDecisions(key, ids, 'flagged'))}
        onRunUpdated={onRunUpdated} onFilesChanged={reload} />
      {restoring && <RestoreModal onDismiss={() => setRestoring(false)} onFilesChanged={reload} />}
    </div>
  );
}

interface PersonRowProps {
  person: TakedownSession;
  label: string;
  selected: boolean;
  locked: boolean;
  onSelect: (id: string) => void;
  onRemove: (id: string) => void;
  onRefresh: (session: TakedownSession) => void;
}

function PersonRow({ person, label, selected, locked, onSelect, onRemove, onRefresh }: PersonRowProps) {
  const row = useRef<HTMLLIElement>(null);
  const [pollError, setPollError] = useState('');
  const id = person.session_id;
  const scanning = person.status === 'scanning';

  useLayoutEffect(() => {
    const list = row.current?.parentElement;
    if (!selected || !list || !row.current) return;
    const { offsetTop, offsetHeight } = row.current;
    if (offsetTop < list.scrollTop) list.scrollTop = offsetTop;
    else if (offsetTop + offsetHeight > list.scrollTop + list.clientHeight) {
      list.scrollTop = offsetTop + offsetHeight - list.clientHeight;
    }
  }, [selected]);

  useEffect(() => {
    if (!scanning) return;
    let stopped = false;
    let fetching = false;
    const timer = window.setInterval(async () => {
      if (fetching) return;
      fetching = true;
      try {
        const next = await getTakedownSession(id);
        if (!stopped) {
          onRefresh(next);
          setPollError('');
        }
      } catch (reason) {
        if (!stopped) setPollError('Retrying scan progress. ' + message(reason));
      } finally {
        fetching = false;
      }
    }, 750);
    return () => {
      stopped = true;
      window.clearInterval(timer);
    };
  }, [id, scanning, onRefresh]);

  return (
    <li ref={row} className="td-person" data-selected={selected}>
      <button className="td-person-select" type="button" aria-pressed={selected} title={label}
        onClick={() => onSelect(id)}>
        <span className="td-truncate">{label}</span>
        {scanning && <span className="td-scanning" role="status" aria-label="Scanning" title="Scanning" />}
        <span className={person.counts.flagged ? 'td-flag-count' : 'td-quiet'}>
          {number.format(person.counts.flagged)} flagged
        </span>
      </button>
      <button className="td-icon" type="button" disabled={locked || scanning} onClick={() => onRemove(id)}
        title={'Remove ' + label} aria-label={'Remove ' + label}>
        <X size={15} aria-hidden="true" />
      </button>
      {scanning && pollError && <p role="alert">{pollError}</p>}
    </li>
  );
}

interface FolderFieldProps {
  label: string;
  prompt: string;
  value: string;
  onChange: (path: string) => void;
  disabled: boolean;
  childName?: string;
  onPicking?: (picking: boolean) => void;
}

function FolderField({ label, prompt, value, onChange, disabled, childName, onPicking }: FolderFieldProps) {
  const id = useId();
  const [picking, setPicking] = useState(false);
  const [error, setError] = useState('');

  async function choose() {
    setPicking(true);
    onPicking?.(true);
    setError('');
    try {
      const { path, cancelled } = await pickFolder(prompt);
      if (!cancelled && path) {
        onChange(childName ? path.replace(/\/+$/, '') + '/' + childName : path);
      }
    } catch {
      setError('Could not open the folder picker. Enter the path manually.');
    } finally {
      setPicking(false);
      onPicking?.(false);
    }
  }

  return (
    <div className="td-field">
      <label htmlFor={id}>{label}</label>
      <div className="td-folder">
        <input id={id} value={value} required disabled={disabled || picking} placeholder="/path/to/folder"
          data-initial-focus
          autoComplete="off" spellCheck={false}
          onChange={event => { setError(''); onChange(event.target.value); }} />
        <button type="button" disabled={disabled || picking} onClick={choose}>
          {picking ? 'Choosing...' : 'Choose folder...'}
        </button>
      </div>
      {error && <p role="alert">{error}</p>}
    </div>
  );
}

interface SearchProps extends Pick<TakedownModeProps, 'runs'> {
  runId: string;
  session: TakedownSession | null;
  busy: boolean;
  scanning: boolean;
  job: Job | null;
  update: (kind: Job, operation: Operation) => Promise<void>;
  draft: PersonDraft;
  changeDraft: ChangeDraft;
}

// The session exposes face crops only. Preview the user's local file while
// its reference is present, without storing an additional copy on the server.
function ReferencePreview({ file }: { file?: File }) {
  const [url, setUrl] = useState('');
  useEffect(() => {
    if (!file || !URL.createObjectURL) return;
    const preview = URL.createObjectURL(file);
    setUrl(preview);
    return () => URL.revokeObjectURL(preview);
  }, [file]);
  if (!file || !url) return null;
  return <img src={url} alt="" width="36" height="36" decoding="async" onError={() => setUrl('')} />;
}

function SearchFields({ runs, runId, session, busy, scanning, job, update, draft, changeDraft }: SearchProps) {
  const { label, source, album, uploadError, previews } = draft;
  const [picking, setPicking] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const references = session?.references ?? [];
  const validSource = source === 'album' ? !!album.trim() : runs.some(run => run.run_id === runId);
  const canScan = !busy && !scanning && !picking && selectedFaces(session).length > 0;

  function upload(files: File[]) {
    if (busy || !files.length) return;
    if (files.length + references.length > 5) {
      changeDraft({ uploadError: 'Use up to 5 photos. Remove a photo to make room.' });
      return;
    }
    if (files.some(file => !/\.(png|jpe?g|webp|heic)$/i.test(file.name))) {
      changeDraft({ uploadError: 'Choose PNG, JPEG, WebP or HEIC photos.' });
      return;
    }
    changeDraft({ uploadError: '' });
    void update('upload', async id => {
      const next = await uploadTakedownReferences(id, files);
      const added = next.references.filter(ref => !references.some(old => old.ref_id === ref.ref_id));
      const updated = new Map(previews);
      for (const ref of added) {
        // Some uploads may have been skipped, so never pair previews by position.
        const candidates = files.filter(file => file.name === ref.filename);
        if (candidates.length === 1) updated.set(ref.ref_id, candidates[0]);
      }
      changeDraft({
        previews: updated,
        uploadError: added.length < files.length ? 'Some photos had no detectable face. Try a clearer photo.' : '',
      }, id);
      return next;
    });
  }

  function removeReference(refId: string) {
    void update('edit', async id => {
      const next = await deleteTakedownReference(id, refId);
      const updated = new Map(previews);
      updated.delete(refId);
      changeDraft({ previews: updated, uploadError: '' }, id);
      return next;
    });
  }

  function scan(expand = false) {
    // Additional angles belong to the confirmed photos' original search, even
    // when the user has since typed another folder into the form.
    const kind = expand && session ? session.source_kind : source;
    const directory = expand ? session?.album_dir : album.trim();
    const run = expand ? session?.run_id : runId;
    void update('scan', id => startTakedownScan(id, {
      source_kind: kind,
      ...(kind === 'album' ? { album_dir: directory ?? undefined } : { run_id: run ?? undefined }),
      person_label: label.trim(),
      expand_confirmed: expand,
    }));
  }

  return (
    <>
      <section>
        <h2>Person to find</h2>
        <label className="td-field">
          <span>Person label <span className="td-quiet">(optional)</span></span>
          <input placeholder="Opt-out attendee" value={label} disabled={busy} autoComplete="off"
            onChange={event => changeDraft({ label: event.target.value })} />
        </label>
        <label className="td-drop" data-over={dragOver} aria-disabled={busy || references.length >= 5}
          onDragOver={event => { event.preventDefault(); if (!busy) setDragOver(true); }}
          onDragLeave={() => setDragOver(false)}
          onDrop={event => {
            event.preventDefault();
            setDragOver(false);
            upload(Array.from(event.dataTransfer.files));
          }}>
          <Upload size={21} aria-hidden="true" />
          <span>{job === 'upload' ? 'Finding faces...' : 'Drop 1 to 5 photos of the person'}</span>
          <span className="td-quiet">PNG, JPEG, WebP or HEIC</span>
          <input type="file" className="studio-sr" multiple disabled={busy || references.length >= 5}
            accept="image/png,image/jpeg,image/webp,image/heic,.heic"
            onChange={event => {
              upload(Array.from(event.target.files ?? []));
              event.target.value = '';
            }} />
        </label>
        {uploadError && <p role="alert">{uploadError}</p>}
        {references.map(ref => (
          <div key={ref.ref_id} className="td-reference">
            <div className="td-line">
              <ReferencePreview file={previews.get(ref.ref_id)} />
              <span className="td-truncate" title={ref.filename}>{ref.filename}</span>
              <button type="button" className="td-icon" aria-label={'Remove ' + ref.filename} disabled={busy}
                onClick={() => removeReference(ref.ref_id)}>
                <X size={16} aria-hidden="true" />
              </button>
            </div>
            {ref.faces.length === 0 && <p className="td-quiet">No face found. Try a clearer photo.</p>}
            {ref.faces.length > 1 && <p className="td-quiet">Click the person's face to select it.</p>}
            <div className="td-faces">
              {ref.faces.map((face, i) => (
                <button type="button" key={face.face_id} disabled={busy} aria-pressed={face.selected}
                  aria-label={'Face ' + (i + 1) + ' in ' + ref.filename}
                  onClick={() => update('edit', id => toggleTakedownFace(id, face.face_id, !face.selected))}>
                  <img src={face.crop_url} alt="" width="56" height="56" />
                  {face.selected && <span><Check size={13} strokeWidth={3} aria-hidden="true" /></span>}
                </button>
              ))}
            </div>
          </div>
        ))}
      </section>
      <section>
        <h2>Where to search</h2>
        <div className="td-switch" role="group" aria-label="Search source">
          <button type="button" aria-pressed={source === 'album'} disabled={busy || picking}
            onClick={() => changeDraft({ source: 'album' })}>Album folder</button>
          <button type="button" aria-pressed={source === 'run'} disabled={busy || picking}
            onClick={() => changeDraft({ source: 'run' })}>Existing run</button>
        </div>
        {source === 'album' ? (
          <FolderField label="Album path" prompt="Select photo album folder" value={album}
            onChange={value => changeDraft({ album: value })} disabled={busy} onPicking={setPicking} />
        ) : (
          <label className="td-field">
            Run
            <select value={runId} disabled={busy || !runs.length} onChange={event => changeDraft({ runId: event.target.value })}>
              {!validSource && <option value={runId} disabled>{runId ? 'Run unavailable' : 'No runs with photos'}</option>}
              {runs.map(run => <option value={run.run_id} key={run.run_id}>{run.display_label}</option>)}
            </select>
          </label>
        )}
        <button className="td-primary" type="button" disabled={!canScan || !validSource} onClick={() => scan()}>
          {job === 'scan' ? 'Starting scan...' : 'Find photos'}
        </button>
        {session?.status === 'scanning' && (
          <div className="td-progress" role="status">
            <progress aria-label="Scanning photos" value={session.total ? session.scanned : undefined}
              max={session.total || 1} />
            Scanning · {number.format(session.scanned)} / {number.format(session.total)}
          </div>
        )}
        {session?.status === 'complete' && session.counts.flagged > 0 && (
          <button type="button" disabled={!canScan} onClick={() => scan(true)}
            title="Search the same photos using the faces you flagged">Find more angles</button>
        )}
      </section>
    </>
  );
}

type Selection = { id: string; index: number };

interface ActionContext {
  peopleWithFlags: TakedownSession[];
  totalFlaggedUnique: number;
  onRunUpdated: () => void;
  onFilesChanged: () => Promise<void>;
}

interface ResultsProps extends ActionContext {
  session: TakedownSession | null;
  busy: boolean;
  notice: React.ReactNode;
  draft: PersonDraft;
  changeDraft: ChangeDraft;
  onDecide: Decide;
  onBatch: (ids: string[]) => void;
}

function Results({ session, busy, notice, draft, changeDraft, onDecide, onBatch, ...actions }: ResultsProps) {
  const { tab, threshold, showFaceBox } = draft;
  const [applying, setApplying] = useState<TakedownSession | null>(null);
  const [viewing, setViewing] = useState<Selection | null>(null);
  const sheet = useRef<HTMLDivElement>(null);
  const lastViewed = useRef<number | null>(null);
  const lists = useMemo(() => {
    const result: Record<TakedownDecision, TakedownMatch[]> = { pending: [], flagged: [], dismissed: [] };
    for (const match of session?.matches ?? []) {
      if (match.decision !== 'pending' || match.similarity >= threshold / 100) {
        result[match.decision].push(match);
      }
    }
    return result;
  }, [session?.matches, threshold]);
  const photos = session?.status === 'scanning' ? [] : lists[tab];
  const high = tab === 'pending' ? photos.filter(photo => photo.similarity >= 0.5) : [];
  const flagged = lists.flagged.length;
  const applyCount = flagged || actions.totalFlaggedUnique;
  const canApply = session?.status === 'complete' || actions.peopleWithFlags.some(s => s.session_id !== session?.session_id);
  const found = viewing ? photos.findIndex(photo => photo.photo_id === viewing.id) : -1;
  // Saving a decision removes that photo from this queue. Keep its position.
  const index = found >= 0 ? found : Math.min(viewing?.index ?? 0, photos.length - 1);
  const current = viewing ? photos[index] : undefined;
  const source = session?.source_kind === 'run' ? session.run_id : session?.album_dir;

  useLayoutEffect(() => {
    if (sheet.current) sheet.current.scrollTop = 0;
  }, [session?.session_id, tab]);

  function open(i: number) {
    const photo = photos[i];
    if (photo) setViewing({ id: photo.photo_id, index: i });
  }

  useLayoutEffect(() => {
    if (current) {
      lastViewed.current = index;
      return;
    }
    if (lastViewed.current === null) return;
    const button = sheet.current?.querySelectorAll<HTMLButtonElement>('.td-photo')[lastViewed.current];
    lastViewed.current = null;
    if (viewing) setViewing(null);
    (button ?? sheet.current)?.focus({ preventScroll: true });
    button?.scrollIntoView({ block: 'nearest' });
  }, [viewing, current, index]);

  const boxToggle = (
    <label className="td-check">
      <input type="checkbox" checked={showFaceBox} onChange={event => changeDraft({ showFaceBox: event.target.checked })} />
      Face box
    </label>
  );

  return (
    <section className="td-results" aria-label="Photo takedown results">
      <header className="td-toolbar">
        <div className="td-title-row">
          <div className="td-title">
            <h1>Photo takedown</h1>
            {source && <span className="td-quiet td-truncate" title={source}>{source}</span>}
          </div>
          {high.length > 0 && (
            <button type="button" disabled={busy} title={'Flag ' + high.length + ' visible matches'}
              onClick={() => onBatch(high.map(photo => photo.photo_id))}>Flag ≥ 50%</button>
          )}
          <button className="td-primary" type="button" disabled={busy || !applyCount || !canApply}
            aria-haspopup="dialog"
            onClick={event => { event.currentTarget.focus(); setApplying(session); }}>
            Apply takedown ({number.format(applyCount)})
          </button>
        </div>
        <div className="td-filter-row">
          <div className="td-tabs" role="group" aria-label="Photo decisions">
            {queueKeys.map(key => (
              <button type="button" key={key} aria-pressed={tab === key} onClick={() => changeDraft({ tab: key })}>
                {queues[key]} <span>({number.format(lists[key].length)})</span>
              </button>
            ))}
          </div>
          <div className="td-controls">
            <label className="td-sensitivity">
              Sensitivity
              <input type="range" min="22" max="55" step="1" value={threshold}
                aria-label="Sensitivity" aria-valuetext={threshold + '% minimum similarity'}
                onChange={event => changeDraft({ threshold: event.target.valueAsNumber })} />
              <span>{threshold}%</span>
            </label>
            {boxToggle}
          </div>
        </div>
        {!current && notice}
      </header>
      <div className="td-sheet" ref={sheet} tabIndex={-1}>
        {photos.length ? (
          <div className="td-grid">
            {photos.map((photo, i) => (
              <MatchTile key={session?.session_id + ':' + photo.photo_id + ':' + photo.file_exists}
                photo={photo} index={i} disabled={busy}
                onOpen={setViewing} onDecide={onDecide} />
            ))}
          </div>
        ) : <EmptyResults session={session} tab={tab} threshold={threshold} />}
      </div>
      {current && (
        <TakedownLightbox photo={current} index={index} count={photos.length} onOpen={open}
          faces={selectedFaces(session)} showFaceBox={showFaceBox} boxToggle={boxToggle}
          disabled={busy} onDecide={onDecide} notice={notice} onDismiss={() => setViewing(null)} />
      )}
      {applying && (
        <ActionModal {...actions} session={applying} onDismiss={() => setApplying(null)} />
      )}
    </section>
  );
}

function EmptyResults({ session, tab, threshold }: {
  session: TakedownSession | null;
  tab: TakedownDecision;
  threshold: number;
}) {
  let title = 'Find photos of one person';
  let detail = 'Add a reference photo, select their face and choose where to search.';
  if (session?.status === 'scanning') {
    title = 'Looking for matches';
    detail = 'You can review the results when the scan finishes.';
  } else if (session?.status === 'failed') {
    title = 'Scan interrupted';
    detail = 'Check the reference photos and search source, then try again.';
  } else if (tab !== 'pending') {
    title = tab === 'flagged' ? 'No flagged photos' : 'No dismissed photos';
    detail = tab === 'flagged' ? 'Flag photos to include them in a takedown.' : 'Photos marked “Not them” appear here.';
  } else if (session?.status === 'complete') {
    title = 'No photos left to check';
    detail = session.counts.pending && threshold > 22
      ? 'Lower the sensitivity threshold to see more possible matches.'
      : 'Try adding a different reference photo to find more matches.';
  }
  return <div className="td-empty" role="status"><h2>{title}</h2><p>{detail}</p></div>;
}

interface MatchProps {
  photo: TakedownMatch;
  index: number;
  disabled: boolean;
  onDecide: Decide;
}

const MatchTile = memo(function MatchTile({ photo, index, disabled, onDecide, onOpen }: MatchProps & {
  onOpen: (selection: Selection) => void;
}) {
  const [failed, setFailed] = useState(false);
  return (
    <article className="td-tile">
      <button type="button" className="td-photo" aria-haspopup="dialog"
        aria-label={photo.filename + ', ' + similarity(photo) + ' match'}
        onClick={event => {
          event.currentTarget.focus({ preventScroll: true });
          onOpen({ id: photo.photo_id, index });
        }}>
        <span className="td-frame">
          {!photo.file_exists || failed ? 'Preview unavailable' : (
            <img src={photo.thumb_url} alt="" loading="lazy" decoding="async" onError={() => setFailed(true)} />
          )}
          <span className="td-match">
            {photo.face_crop_url && <img src={photo.face_crop_url} alt="" width="40" height="40" loading="lazy" decoding="async" />}
            {similarity(photo)}
          </span>
        </span>
        <span className="td-truncate" title={photo.filename}>{photo.filename}</span>
      </button>
      <div className="td-quick">
        {(['flagged', 'dismissed'] as const).map(decision => (
          <button type="button" key={decision} disabled={disabled || decision === photo.decision}
            aria-label={(decision === 'flagged' ? 'Flag ' : 'Not them, ') + photo.filename}
            title={decision === 'flagged' ? 'Flag' : 'Not them'}
            onClick={event => { event.stopPropagation(); onDecide(photo, decision); }}>
            {decision === 'flagged' ? <X size={17} aria-hidden="true" /> : <Check size={17} aria-hidden="true" />}
          </button>
        ))}
      </div>
    </article>
  );
});

interface LightboxProps extends MatchProps {
  onOpen: (index: number) => void;
  count: number;
  faces: TakedownFace[];
  showFaceBox: boolean;
  boxToggle: React.ReactNode;
  notice: React.ReactNode;
  onDismiss: () => void;
}

function TakedownLightbox({
  photo, index, count, faces, showFaceBox, boxToggle, disabled, onDecide, onOpen, notice, onDismiss,
}: LightboxProps) {
  const dialog = useReviewDialog(onDismiss);
  const stage = useRef<HTMLDivElement>(null);
  const [referenceIndex, setReferenceIndex] = useState(0);
  const reference = faces[referenceIndex] ?? faces[0];
  const close = () => dialog.ref.current?.close();

  function shortcut(event: KeyboardEvent<HTMLDialogElement>) {
    if (event.defaultPrevented || event.nativeEvent.isComposing || event.keyCode === 229 ||
        event.metaKey || event.ctrlKey || event.altKey) return;
    const target = event.target;
    if (target instanceof Element && target.closest('input, select, textarea, [contenteditable]')) return;
    const key = event.key.toLowerCase();
    if ((key === ' ' || key === 'enter') && event.repeat) {
      event.preventDefault();
      return;
    }
    if (key === ' ' && target instanceof Element && target.closest('button')) return;
    switch (key) {
      case ' ': close(); break;
      case 'arrowleft': onOpen(index - 1); break;
      case 'arrowright': onOpen(index + 1); break;
      case 'k':
      case 'a':
      case '1':
        if (!event.repeat && !disabled) onDecide(photo, 'dismissed');
        break;
      case 'r':
      case '2':
        if (!event.repeat && !disabled) onDecide(photo, 'flagged');
        break;
      default: return; // Escape uses native dialog dismissal.
    }
    event.preventDefault();
  }

  return (
    <dialog {...dialog} closedby="any" className="td-dialog td-lightbox" aria-label="Check photo"
      onKeyDown={shortcut} onClick={event => {
        if (event.detail && dialog.ref.current?.open && event.target instanceof Element && event.target.closest('button')) {
          stage.current?.focus({ preventScroll: true });
        }
      }}>
      <header className="td-light-header">
        <div className="td-filename" aria-live="polite" aria-atomic="true">
          <h2 className="td-truncate" title={photo.filename}>{photo.filename}</h2>
          <span>{similarity(photo)} match · {index + 1} / {count}</span>
        </div>
        <div className="td-comparison">
          {reference && (
            <button type="button" disabled={faces.length < 2} title={faces.length > 1 ? 'Show next reference' : undefined}
              onClick={() => setReferenceIndex(i => (i + 1) % faces.length)}>
              Reference <img src={reference.crop_url} alt="" width="44" height="44" />
            </button>
          )}
          <span>
            Found
            {photo.face_crop_url
              ? <img src={photo.face_crop_url} alt="" width="44" height="44" />
              : <span>Unavailable</span>}
          </span>
        </div>
        {boxToggle}
        <button type="button" className="td-icon" aria-label="Close lightbox" title="Close (Esc)" onClick={close}>
          <X size={22} aria-hidden="true" />
        </button>
      </header>
      {notice}
      <div className="td-stage" ref={stage} tabIndex={0} data-initial-focus role="region" aria-label="Photo preview">
        <FaceCanvas key={photo.photo_id} photo={photo} showFaceBox={showFaceBox} />
        <button type="button" className="td-arrow td-prev" disabled={index === 0} aria-label="Previous photo"
          aria-keyshortcuts="ArrowLeft" onClick={() => onOpen(index - 1)}>
          <ChevronLeft size={32} aria-hidden="true" />
        </button>
        <button type="button" className="td-arrow td-next" disabled={index === count - 1} aria-label="Next photo"
          aria-keyshortcuts="ArrowRight" onClick={() => onOpen(index + 1)}>
          <ChevronRight size={32} aria-hidden="true" />
        </button>
        <footer className="td-glass">
          <button type="button" aria-keyshortcuts="Escape" onClick={close}>Back <kbd>Esc</kbd></button>
          <button type="button" aria-keyshortcuts="k a 1" disabled={disabled || photo.decision === 'dismissed'}
            onClick={() => onDecide(photo, 'dismissed')}>Not them <kbd>K</kbd></button>
          <button type="button" aria-keyshortcuts="r 2" disabled={disabled || photo.decision === 'flagged'}
            onClick={() => onDecide(photo, 'flagged')}>Flag <kbd>R</kbd></button>
        </footer>
      </div>
    </dialog>
  );
}

const fitView = { scale: 1, x: 0, y: 0 };
function boundedView(scale: number, x: number, y: number) {
  if (scale <= 1) return fitView;
  // Allow even a face at the edge of the image to reach the center.
  const limit = scale / 2;
  return { scale, x: Math.max(-limit, Math.min(limit, x)), y: Math.max(-limit, Math.min(limit, y)) };
}

function FaceCanvas({ photo, showFaceBox }: { photo: TakedownMatch; showFaceBox: boolean }) {
  const viewport = useRef<HTMLDivElement>(null);
  const image = useRef<HTMLImageElement>(null);
  const pointer = useRef<{ id: number; x: number; y: number; moved: boolean } | null>(null);
  const [dragging, setDragging] = useState(false);
  const [failed, setFailed] = useState(!photo.file_exists);
  const [view, setView] = useState(fitView);
  const [fit, setFit] = useState({ width: 0, height: 0 });

  useLayoutEffect(() => {
    const pane = viewport.current!;
    const img = image.current;
    if (!img) return;
    function measure() {
      if (!img?.naturalWidth || !img.naturalHeight) return;
      const { naturalWidth, naturalHeight } = img;
      const rect = pane.getBoundingClientRect();
      const ratio = Math.min(rect.width / naturalWidth, rect.height / naturalHeight);
      setFit({ width: naturalWidth * ratio, height: naturalHeight * ratio });
    }
    const observer = new ResizeObserver(measure);
    observer.observe(pane);
    img.addEventListener('load', measure);
    measure();
    return () => {
      observer.disconnect();
      img.removeEventListener('load', measure);
    };
  }, [failed]);

  // All offsets are fractions of the *fitted* photo, never the letterboxed
  // viewport. This also preserves the point of interest across resizes.
  const { width, height } = fit;
  const [x1, y1, x2, y2] = photo.face_bbox;

  useEffect(() => {
    const pane = viewport.current!;
    function zoom(event: WheelEvent) {
      event.preventDefault();
      if (!width || !height) return;
      const rect = pane.getBoundingClientRect();
      const x = (event.clientX - rect.left - rect.width / 2) / width;
      const y = (event.clientY - rect.top - rect.height / 2) / height;
      const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? rect.height : 1;
      const factor = Math.exp(-event.deltaY * unit * 0.0025);
      setView(prev => {
        const scale = Math.max(1, Math.min(4, prev.scale * factor));
        const ratio = scale / prev.scale;
        return boundedView(scale, x + (prev.x - x) * ratio, y + (prev.y - y) * ratio);
      });
    }
    pane.addEventListener('wheel', zoom, { passive: false });
    return () => pane.removeEventListener('wheel', zoom);
  }, [width, height]);

  function start(event: PointerEvent<HTMLDivElement>) {
    if (!event.isPrimary || event.button !== 0 || failed) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    pointer.current = { id: event.pointerId, x: event.clientX, y: event.clientY, moved: false };
    setDragging(view.scale > 1);
  }

  function move(event: PointerEvent<HTMLDivElement>) {
    const drag = pointer.current;
    if (!drag || drag.id !== event.pointerId) return;
    const dx = event.clientX - drag.x;
    const dy = event.clientY - drag.y;
    if (!drag.moved && Math.hypot(dx, dy) < 3) return;
    drag.moved = true;
    drag.x = event.clientX;
    drag.y = event.clientY;
    if (width && height && view.scale > 1) {
      setView(prev => boundedView(prev.scale, prev.x + dx / width, prev.y + dy / height));
    }
  }

  function finish(event: PointerEvent<HTMLDivElement>) {
    const drag = pointer.current;
    if (!drag || drag.id !== event.pointerId) return;
    pointer.current = null;
    setDragging(false);
    if (event.type !== 'pointerup' || drag.moved || Math.hypot(event.clientX - drag.x, event.clientY - drag.y) >= 3) return;
    const scale = 2.4;
    setView(view.scale > 1 ? fitView : boundedView(scale,
      (0.5 - (x1 + x2) / 2) * scale, (0.5 - (y1 + y2) / 2) * scale));
  }

  return (
    <div ref={viewport} className="td-viewport" data-zoomed={view.scale > 1} data-dragging={dragging}
      onPointerDown={start} onPointerMove={move} onPointerUp={finish} onPointerCancel={finish}
      onLostPointerCapture={finish}>
      {failed ? <p role="status">Full photo unavailable</p> : (
        <>
          <img ref={image} src={photo.full_url} draggable={false} alt={photo.filename} onError={() => setFailed(true)}
            style={{ transform: 'translate3d(' + view.x * width + 'px,' + view.y * height + 'px,0) scale(' + view.scale + ')' }} />
          {showFaceBox && width > 0 && x2 > x1 && y2 > y1 && (
            <span className="td-face-box" aria-hidden="true" style={{
              width: (x2 - x1) * width * view.scale,
              height: (y2 - y1) * height * view.scale,
              marginLeft: ((x1 - 0.5) * view.scale + view.x) * width,
              marginTop: ((y1 - 0.5) * view.scale + view.y) * height,
            }} />
          )}
        </>
      )}
    </div>
  );
}

const actionLabels: Record<TakedownActionMode, string> = {
  exclude_from_run: 'Exclude from run export',
  export_flagged_list: 'Export flagged list & review folder',
  export_clean_album: 'Export clean album without flagged photos',
  quarantine_move: 'Move originals to quarantine folder',
};
const modes = Object.keys(actionLabels) as TakedownActionMode[];

interface RestoreProps {
  onDismiss: () => void;
  onFilesChanged: () => Promise<void>;
}

// Keep both entry points in sync. A restored photo can belong to several
// sessions, including people outside the scope of the original action.
function useQuarantineRestore(onFilesChanged: RestoreProps['onFilesChanged']) {
  const [restoring, setRestoring] = useState(false);
  const [restored, setRestored] = useState<TakedownRestoreQuarantineResponse | null>(null);
  const [error, setError] = useState('');

  async function restore(directory: string) {
    if (restoring || restored || !directory) return;
    setRestoring(true);
    setError('');
    try {
      const response = await restoreTakedownQuarantine(directory);
      setRestored(response);
      await onFilesChanged();
    } catch (reason) {
      if (reason instanceof ApiError) {
        setError(reason.message);
      } else {
        setError('Could not confirm the restore. Check the original files before retrying.');
        await onFilesChanged();
      }
    } finally {
      setRestoring(false);
    }
  }

  const feedback = (
    <>
      {error && <p role="alert">{error}</p>}
      {(restored || restoring) && <p role="status">
        {restored
          ? 'Restored ' + number.format(restored.restored_count) + (restored.restored_count === 1 ? ' original file.' : ' original files.')
          : 'Restoring original files...'}
      </p>}
    </>
  );
  return { restore, restoring, restored, feedback, clearError: () => setError('') };
}

function useFileDialog(onDismiss: () => void, busy: boolean) {
  const dialog = useReviewDialog(onDismiss);
  return {
    close: () => dialog.ref.current?.close(),
    props: {
      ...dialog,
      onPointerDownCapture(event: PointerEvent<HTMLDialogElement>) {
        if (busy) event.stopPropagation();
      },
      onKeyDown(event: KeyboardEvent<HTMLDialogElement>) {
        if (event.repeat && event.key === 'Enter') event.preventDefault();
      },
      onCancel(event: React.SyntheticEvent<HTMLDialogElement>) {
        if (busy) event.preventDefault();
      },
    },
  };
}

function RestoreModal({ onDismiss, onFilesChanged }: RestoreProps) {
  const title = useId();
  const [directory, setDirectory] = useState('');
  const [picking, setPicking] = useState(false);
  const { restore, restoring, restored, feedback, clearError } = useQuarantineRestore(onFilesChanged);
  const { props, close } = useFileDialog(onDismiss, restoring);
  const done = useRef<HTMLButtonElement>(null);

  useLayoutEffect(() => {
    if (restored && !restoring) done.current?.focus();
  }, [restored, restoring]);

  return (
    <dialog {...props} closedby="any" className="td-dialog td-action" aria-labelledby={title}>
      <header className="td-line">
        <h2 id={title}>{restored ? 'Files restored' : 'Restore quarantine'}</h2>
        <button type="button" className="td-icon" aria-label="Close restore" disabled={restoring} onClick={close}>
          <X size={18} aria-hidden="true" />
        </button>
      </header>
      <form className="td-action-body" onSubmit={event => {
        event.preventDefault();
        if (!picking) void restore(directory.trim());
      }}>
        {!restored && (
          <>
            <p className="td-quiet">
              Choose the folder containing restore-map.json to return the files to their original locations.
            </p>
            <FolderField label="Quarantine folder" prompt="Select quarantine folder" value={directory}
              disabled={restoring} onPicking={setPicking} onChange={value => { setDirectory(value); clearError(); }} />
          </>
        )}
        {feedback}
        <footer>
          {restored ? (
            <button ref={done} type="button" className="td-primary" disabled={restoring} onClick={close}>Done</button>
          ) : (
            <>
              <button type="button" disabled={restoring} onClick={close}>Cancel</button>
              <button type="submit" className="td-primary" disabled={restoring || picking || !directory.trim()}>
                Restore original files
              </button>
            </>
          )}
        </footer>
      </form>
    </dialog>
  );
}

interface ActionProps extends ActionContext {
  session: TakedownSession;
  onDismiss: () => void;
}

function sharedSource(people: TakedownSession[]) {
  const first = people[0];
  const run = first?.run_id && people.every(s => s.run_id === first.run_id) ? first.run_id : null;
  const album = first?.album_dir && people.every(s => s.album_dir === first.album_dir) ? first.album_dir : null;
  return { run, album, mixed: people.length > 1 && !run && !album };
}

function ActionModal({
  session, peopleWithFlags, totalFlaggedUnique, onRunUpdated, onFilesChanged, onDismiss,
}: ActionProps) {
  const title = useId();
  const path = useRef<HTMLInputElement>(null);
  const done = useRef<HTMLButtonElement>(null);
  const flagged = session.counts.flagged;
  const hasOtherFlags = peopleWithFlags.some(s => s.session_id !== session.session_id);
  const canApplySingle = flagged > 0 && session.status === 'complete';
  const [all, setAll] = useState(!canApplySingle && hasOtherFlags);
  const scope = all ? peopleWithFlags : [session];
  const count = all ? totalFlaggedUnique : flagged;
  const { run, album, mixed } = sharedSource(scope);
  const [mode, setMode] = useState<TakedownActionMode>(run ? 'exclude_from_run' : 'export_flagged_list');
  const [link, setLink] = useState<ExportLinkMode>('clone');
  const [directory, setDirectory] = useState('');
  const [picking, setPicking] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState<TakedownApplyResponse | null>(null);
  const quarantinePath = result?.mode === 'quarantine_move' ? result.output_path : null;
  const [copyNote, setCopyNote] = useState('');
  const { restore, restoring, restored, feedback } = useQuarantineRestore(onFilesChanged);
  const busy = submitting || restoring;
  const { props, close } = useFileDialog(onDismiss, busy);
  const exclude = mode === 'exclude_from_run';
  const move = mode === 'quarantine_move';
  const clean = mode === 'export_clean_album';
  const childName = (move ? 'quarantine' : clean ? 'clean-album' : 'flagged-photos') + '-' + session.session_id.slice(0, 8);
  const waiting = scope.some(s => s.status === 'scanning');
  const canSubmit = !busy && !picking && !waiting && count > 0 && (all || canApplySingle) &&
    (exclude ? !!run : !!directory.trim()) && !(clean && mixed);

  useLayoutEffect(() => {
    if (result && !busy) done.current?.focus();
  }, [result, busy]);

  function changeScope(combined: boolean) {
    setAll(combined);
    setError('');
    const next = sharedSource(combined ? peopleWithFlags : [session]);
    if ((exclude && !next.run) || (clean && next.mixed)) {
      setMode('export_flagged_list');
      setDirectory('');
    }
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!canSubmit) return;
    setSubmitting(true);
    setError('');
    try {
      const request = {
        mode,
        ...(!exclude && { export_dir: directory.trim() }),
        ...(!exclude && !move && { link_mode: link }),
      };
      const response = all
        ? await applyTakedownBatchAction({ ...request, session_ids: peopleWithFlags.map(s => s.session_id) })
        : await applyTakedownAction(session.session_id, request);
      setResult(response);
      if (response.mode === 'exclude_from_run') onRunUpdated();
      if (response.mode === 'quarantine_move') await onFilesChanged();
    } catch (reason) {
      if (reason instanceof ApiError) {
        setError(reason.message);
      } else {
        setError('Could not confirm the result. Check ' + (exclude ? 'the run' : 'the target folder') + ' before retrying.');
        if (move) await onFilesChanged();
      }
    } finally {
      setSubmitting(false);
    }
  }

  async function copy() {
    if (!result?.output_path) return;
    try {
      await navigator.clipboard.writeText(result.output_path);
      setCopyNote('Path copied.');
    } catch {
      path.current?.focus();
      path.current?.select();
      setCopyNote('Copy the selected path with your keyboard.');
    }
  }

  return (
    <dialog {...props} closedby="any" className="td-dialog td-action" aria-labelledby={title}>
      <header className="td-line">
        <h2 id={title}>{restored ? 'Files restored' : result ? 'Takedown complete' : 'Apply takedown'}</h2>
        <button type="button" className="td-icon" onClick={close} disabled={busy} aria-label="Close takedown">
          <X size={18} aria-hidden="true" />
        </button>
      </header>
      {result ? (
        <div className="td-action-body">
          {!restored && <p role="status">{result.message}</p>}
          {!restored && result.output_path && (
            <label className="td-field">
              Output path
              <input ref={path} value={result.output_path} readOnly onFocus={event => event.target.select()} />
            </label>
          )}
          {!restored && copyNote && <p role="status">{copyNote}</p>}
          {!restored && quarantinePath && (
            <button type="button" disabled={busy} onClick={() => restore(quarantinePath)}>
              Undo quarantine (restore files)
            </button>
          )}
          {feedback}
          <footer>
            {!restored && result.output_path && <button type="button" onClick={copy}>Copy path</button>}
            <button ref={done} type="button" className="td-primary" disabled={busy} onClick={close}>Done</button>
          </footer>
        </div>
      ) : (
        <form className="td-action-body" onSubmit={submit}>
          {hasOtherFlags ? (
            <fieldset className="td-choices td-scope" disabled={busy || picking}>
              <legend>Scope</legend>
              <label>
                <input type="radio" name="scope" value="person" checked={!all} disabled={!canApplySingle}
                  data-initial-focus={!all || undefined} onChange={() => changeScope(false)} />
                <span>This person only
                  <span className="td-quiet">{number.format(flagged)} {flagged === 1 ? 'photo' : 'photos'}</span>
                </span>
              </label>
              <label>
                <input type="radio" name="scope" value="all" checked={all} data-initial-focus={all || undefined}
                  onChange={() => changeScope(true)} />
                <span>All queued people
                  <span className="td-quiet">
                    {number.format(totalFlaggedUnique)} unique {totalFlaggedUnique === 1 ? 'photo' : 'photos'} across{' '}
                    {number.format(peopleWithFlags.length)} {peopleWithFlags.length === 1 ? 'person' : 'people'}
                  </span>
                </span>
              </label>
            </fieldset>
          ) : <p>{number.format(flagged)} {flagged === 1 ? 'photo' : 'photos'} flagged</p>}
          {(waiting || mixed || run || album) && (
            <p className="td-quiet">
              {waiting ? 'Wait for the selected scans to finish.'
                : run || album || 'These people have different sources. Clean exports require one shared album or run.'}
            </p>
          )}
          <fieldset disabled={busy || picking} className="td-choices">
            <legend>Action</legend>
            {modes.filter(key => run || key !== 'exclude_from_run').map(key => (
              <label key={key}>
                <input type="radio" name="action" value={key} checked={mode === key}
                  disabled={key === 'export_clean_album' && mixed}
                  data-initial-focus={!hasOtherFlags && mode === key || undefined}
                  onChange={() => { setMode(key); setDirectory(''); setError(''); }} />
                {actionLabels[key]}
              </label>
            ))}
          </fieldset>
          {move ? (
            <p className="td-warning" role="alert">
              <strong>This moves the original files out of the album.</strong> Keep the quarantine folder and
              its restore-map.json file to move each photo back to its original location.
            </p>
          ) : (
            <p className="td-quiet">
              {exclude ? 'Marks flagged photos as rejected in this run. Original files stay in place.'
                : clean ? 'Exports every scanned photo except the ones you flagged.'
                : 'Includes the flagged photos, a .txt filename list and a .csv report.'}
            </p>
          )}
          {!exclude && (
            <FolderField key={mode} label="Target folder" prompt="Select parent folder for takedown"
              childName={childName} value={directory} onChange={value => { setDirectory(value); setError(''); }}
              disabled={busy} onPicking={setPicking} />
          )}
          {!exclude && !move && (
            <fieldset className="td-links" disabled={busy}>
              <legend>Link mode</legend>
              <label><input type="radio" name="link" value="clone" checked={link === 'clone'}
                onChange={() => setLink('clone')} /> APFS clone</label>
              <label><input type="radio" name="link" value="symlink" checked={link === 'symlink'}
                onChange={() => setLink('symlink')} /> Symlink</label>
            </fieldset>
          )}
          {error && <p role="alert">{error}</p>}
          <footer>
            <button type="button" disabled={busy} onClick={close}>Cancel</button>
            <button type="submit" className="td-primary" disabled={!canSubmit}>
              {busy ? 'Applying...' : move ? 'Move originals' : 'Apply takedown'}
            </button>
          </footer>
        </form>
      )}
    </dialog>
  );
}
