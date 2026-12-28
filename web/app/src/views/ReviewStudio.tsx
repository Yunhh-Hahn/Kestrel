import {
  memo, useCallback, useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type CSSProperties,
} from 'react';
import { Check, CircleAlert, Images, Info, Layers, X } from 'lucide-react';
import { ApiError, getManifest, saveTransaction, saveOverride } from '../api';
import { ExportDialog } from '../components/ExportDialog';
import { LoupeDialog } from '../components/LoupeDialog';
import { errorMessage, formatNumber, formatPercent, formatPhotoCount } from '../format';
import { useTriageKeyboard, type TriageActions } from '../hooks/useTriageKeyboard';
import { nextLoupePhoto } from '../reviewSequence';
import type {
  ManifestResponse, PhotoItem, TriageDecision, TriageOverride,
} from '../types';
import '../styles/review.css';

const tiers = { needs_review: 'To review', ready: 'Ready', rejected: 'Rejected' };
type Tier = keyof typeof tiers;
const tierKeys = Object.keys(tiers) as Tier[];
const statusLabels = {
  auto_attributed: 'Auto-matched', approved: 'Kept by you', needs_review: 'To review', rejected: 'Rejected',
};
const sortLabels = { rank: 'Rank', confidence: 'Confidence', filename: 'Filename' };
type Sort = keyof typeof sortLabels;
type ReviewModal = { kind: 'export' } | { kind: 'loupe'; trigger: Element | null; photoId: string };
const byName = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' });

function statusOf(photo: PhotoItem) {
  return photo.override?.decision ?? photo.effective_tier;
}

function tierOf(photo: PhotoItem): Tier {
  const status = statusOf(photo);
  return status === 'auto_attributed' || status === 'approved' ? 'ready' : status;
}

function foldersOf(photo: PhotoItem) {
  if ((photo.route === 'sponsor' || photo.route === 'rep_face_match') && photo.effective_sponsors.length > 1) {
    return [...new Set(photo.effective_sponsors)];
  }
  return [photo.effective_folder || 'Unassigned'];
}

function productWarning(photo: PhotoItem) {
  const warning = photo.product_warning;
  if (!warning || photo.override) return null;
  const { disputed_owner, possible_brand, code, reason } = warning;
  const evidence = reason === 'mark_and_code'
    ? 'The package reads ' + possible_brand + ' ' + code + '.'
    : 'The model number ' + code + ' matches a package labeled ' + possible_brand + ' in another photo.';
  return 'Check ' + disputed_owner + '. ' + evidence;
}

function alsoCheckItems(photo: PhotoItem) {
  if (photo.override || !photo.also_check?.length) return [];
  return photo.also_check;
}

function sortedPhotos(items: PhotoItem[], sort: Sort) {
  const confidence = { high: 3, medium: 2, low: 1 } as Record<string, number>;
  return items.slice().sort((a, b) => {
    if (sort === 'confidence') {
      const score = (b.meta_prob ?? -1) - (a.meta_prob ?? -1);
      const level = (confidence[b.confidence ?? ''] ?? 0) - (confidence[a.confidence ?? ''] ?? 0);
      if (score || level) return score || level;
    }
    if (sort !== 'filename') {
      const rank = (a.stage1_rank ?? Infinity) - (b.stage1_rank ?? Infinity);
      if (rank) return rank;
    }
    return byName.compare(a.filename, b.filename);
  });
}

const emptyCounts = { needs_review: 0, ready: 0, rejected: 0 };

function countPhotosByFolder(items: PhotoItem[]) {
  const totals = new Map<string | null, Record<Tier, number>>();
  for (const photo of items) {
    const tier = tierOf(photo);
    // Count individual photos before filtering or grouping bursts.
    for (const name of [...foldersOf(photo), null]) {
      let summary = totals.get(name);
      if (!summary) {
        summary = { ...emptyCounts };
        totals.set(name, summary);
      }
      summary[tier]++;
    }
  }
  return totals;
}

function filterPhotos(items: PhotoItem[], tier: Tier, folder: string | null, grouped: boolean) {
  const stacks = new Map<string, PhotoItem[]>();
  const eligible = items.filter(photo => tierOf(photo) === tier);
  const visible = (photo: PhotoItem) => folder === null || foldersOf(photo).includes(folder);
  if (!grouped) {
    const matches = eligible.filter(visible);
    return { stacks, matches, tiles: matches };
  }
  for (const photo of eligible) {
    if (!photo.review_stack_id) continue;
    const stack = stacks.get(photo.review_stack_id);
    if (stack) stack.push(photo);
    else stacks.set(photo.review_stack_id, [photo]);
  }

  // The vendor chooses the visible representative, never the scope of the edit.
  const representatives = new Map<string, PhotoItem>();
  for (const [id, stack] of stacks) {
    const candidates = stack.filter(visible);
    if (candidates.length) {
      representatives.set(id, candidates.find(frame => frame.review_stack_representative) ?? candidates[0]);
    }
  }
  const matches = eligible.filter(photo => photo.review_stack_id
    ? representatives.has(photo.review_stack_id) : visible(photo));
  const tiles = matches.filter(photo => !photo.review_stack_id || representatives.get(photo.review_stack_id) === photo);
  return { stacks, matches, tiles };
}

function withOverride(photo: PhotoItem, override: TriageOverride): PhotoItem {
  return {
    ...photo,
    override,
    effective_tier: override.decision === 'approved' ? 'auto_attributed' : override.decision,
    effective_folder: override.folder ?? photo.effective_folder,
    effective_sponsors: !override.folder ? photo.effective_sponsors
      : override.folder === 'Every sponsor' ? [] : [override.folder],
  };
}

function useReviewPhotos(manifest: ManifestResponse) {
  const [items, setItems] = useState(manifest.items);
  const [pending, setPending] = useState(new Set<string>());
  const [unverified, setUnverified] = useState<string[]>([]);
  const [error, setError] = useState('');

  const finish = useCallback((ids: string[]) => {
    setPending(previous => {
      const remaining = new Set(previous);
      for (const id of ids) remaining.delete(id);
      return remaining;
    });
  }, []);

  const reconcile = useCallback(async (ids: string[], subject: string) => {
    setError('Could not confirm the save for ' + subject + '. Checking the manifest…');
    try {
      const fresh = await getManifest(manifest.run_id);
      // A concurrent save on another photo may be newer than this snapshot.
      const affected = new Set(ids);
      const saved = new Map(fresh.items
        .filter(photo => affected.has(photo.id))
        .map(photo => [photo.id, photo]));
      if (saved.size !== affected.size) throw new Error('Missing photos in the manifest.');
      setItems(previous => previous.map(photo => saved.get(photo.id) ?? photo));
      setError('The save response for ' + subject + ' was lost. The studio reloaded the manifest and now shows the saved decisions.');
      finish(ids);
    } catch {
      // Keep these rows pending until we can verify them. Retry only the read.
      setUnverified(previous => [...previous, ...ids]);
    }
  }, [manifest.run_id, finish]);

  function retryReconciliation() {
    setUnverified([]);
    void reconcile(unverified, unverified.length === 1 ? 'one photo' : formatPhotoCount(unverified.length));
  }

  const save = useCallback(async (
    photos: PhotoItem[], decision: TriageDecision, batch: boolean, folder?: string,
  ) => {
    if (photos.some(photo => pending.has(photo.id))) return;
    const before = new Map(photos.map(photo => [photo.id, photo]));
    const ids = [...before.keys()];
    const patches = photos.map(photo => ({
      photo_id: photo.id, decision,
      folder: folder ?? photo.override?.folder ?? null,
      note: photo.override?.note ?? null,
    }));
    const updated_at = new Date().toISOString();
    const optimistic = new Map(patches.map(patch => [patch.photo_id, { ...patch, updated_at }]));
    setPending(previous => new Set([...previous, ...ids]));
    setItems(previous => previous.map(photo => {
      const edit = optimistic.get(photo.id);
      return edit ? withOverride(photo, edit) : photo;
    }));
    try {
      const overrides = batch
        ? (await saveTransaction(manifest.run_id, patches)).overrides
        : { [ids[0]]: (await saveOverride(manifest.run_id, ids[0], patches[0])).override };
      if (ids.some(id => !Object.hasOwn(overrides, id))) throw new Error('Incomplete transaction response.');
      setItems(previous => previous.map(photo =>
        before.has(photo.id) ? withOverride(photo, overrides[photo.id]) : photo));
    } catch (reason) {
      const subject = photos.length > 1 ? formatNumber(photos.length) + ' burst frames' : photos[0].filename;
      if (!(reason instanceof ApiError && reason.status >= 400 && reason.status < 600)) {
        return reconcile(ids, subject);
      }
      setItems(previous => previous.map(photo => before.get(photo.id) ?? photo));
      setError('Could not save ' + subject + '. ' + reason.message);
    }
    finish(ids);
  }, [manifest.run_id, pending, reconcile, finish]);

  const savePhoto = useCallback((photo: PhotoItem, decision: TriageDecision, folder?: string) => {
    void save([photo], decision, false, folder);
  }, [save]);

  const saveStack = useCallback((frames: PhotoItem[], decision: TriageDecision, folder?: string) => {
    void save(frames, decision, true, folder);
  }, [save]);

  return {
    items, pending, savePhoto, saveStack, error, clearError: () => setError(''),
    unverifiedCount: unverified.length, retryReconciliation,
  };
}

interface ReviewStudioProps {
  runId: string | null;
  onJumpToSetup: () => void;
}

export function ReviewStudio({ runId, onJumpToSetup }: ReviewStudioProps) {
  if (!runId) {
    return (
      <section className="review-empty">
        <Images size={32} aria-hidden="true" />
        <h1>No photos to review</h1>
        <p>Choose a completed run above or start a new one.</p>
        <button type="button" className="review-primary" onClick={onJumpToSetup}>Go to setup</button>
      </section>
    );
  }
  return <RunReview key={runId} runId={runId} />;
}

function RunReview({ runId }: { runId: string }) {
  const [manifest, setManifest] = useState<ManifestResponse | null>(null);
  const [error, setError] = useState('');
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let current = true;
    getManifest(runId).then(data => {
      if (current) setManifest(data);
    }).catch(reason => {
      if (current) setError(errorMessage(reason, 'Try again in a moment.'));
    });
    return () => { current = false; };
  }, [runId, attempt]);

  if (manifest) return <ContactSheet manifest={manifest} />;
  return (
    <section className="review-empty">
      {error ? (
        <>
          <h1>Could not load photos</h1>
          <p role="alert">{error}</p>
          <button type="button" onClick={() => { setError(''); setAttempt(n => n + 1); }}>Retry</button>
        </>
      ) : <p role="status">Loading photos…</p>}
    </section>
  );
}

interface Vendor {
  name: string;
  counts: Record<Tier, number>;
}

function firstQueue(totals: Record<Tier, number>): Tier {
  return tierKeys.find(key => totals[key] > 0) ?? 'needs_review';
}

function ContactSheet({ manifest }: { manifest: ManifestResponse }) {
  const {
    items, pending, savePhoto, saveStack, error, clearError, unverifiedCount, retryReconciliation,
  } = useReviewPhotos(manifest);
  const folderCounts = useMemo(() => countPhotosByFolder(items), [items]);
  const { names, vendors } = useMemo(() => {
    const roster = new Set([...manifest.sponsors, ...manifest.items.flatMap(foldersOf)]);
    for (const name of folderCounts.keys()) {
      if (name !== null) roster.add(name);
    }
    const vendors = [...roster].sort(byName.compare).map(name => ({
      name, counts: folderCounts.get(name) ?? emptyCounts,
    }));
    // Shared merchandise is always assignable, even before a run contains any.
    const assignable = new Set([...manifest.sponsors, 'Every sponsor']);
    return { names: [...assignable].sort(byName.compare), vendors };
  }, [manifest, folderCounts]);

  // Pick the starting queue once. Finishing a queue should never start editing a new vendor.
  const [folder, setFolder] = useState<string | null>(() =>
    vendors.find(vendor => vendor.counts.needs_review > 0)?.name ??
    vendors.find(vendor => vendor.counts.ready > 0)?.name ?? null);
  const tierCounts = folderCounts.get(folder) ?? emptyCounts;
  const [tier, setTier] = useState<Tier>(() => firstQueue(tierCounts));
  const [sort, setSort] = useState<Sort>('rank');
  const [grouped, setGrouped] = useState(true);
  const [gridCols, setGridCols] = useState(3);
  const [infoOpen, setInfoOpen] = useState(false);
  const [selection, setSelection] = useState<{ id: string; index: number; order: PhotoItem[] }>({
    id: '', index: 0, order: [],
  });
  const [modal, setModal] = useState<ReviewModal | null>(null);
  const selectedTile = useRef<HTMLButtonElement>(null);
  const sheet = useRef<HTMLDivElement>(null);
  const grid = useRef<HTMLDivElement>(null);
  const infoToggle = useRef<HTMLButtonElement>(null);
  const focusSelection = useRef(false);
  const sizeId = useId();
  const sortId = useId();
  const ordered = useMemo(() => sortedPhotos(items, sort), [items, sort]);
  const { matches, stacks, tiles } = useMemo(
    () => filterPhotos(ordered, tier, folder, grouped), [ordered, tier, folder, grouped],
  );
  const hiddenCount = matches.length - tiles.length;
  const loupeSequence = useMemo(() => {
    const seq: PhotoItem[] = [];
    for (const tile of tiles) {
      if (grouped && tile.review_stack_id) {
        const members = stacks.get(tile.review_stack_id) ?? [];
        if (members.length > 1) {
          seq.push(tile);
          for (const frame of members) {
            if (frame.id !== tile.id) seq.push(frame);
          }
          continue;
        }
      }
      seq.push(tile);
    }
    return seq;
  }, [tiles, stacks, grouped]);

  const active = matches.find(photo => photo.id === selection.id)
    ?? (modal?.kind === 'loupe'
      ? nextLoupePhoto(selection.order, selection.id, loupeSequence)
      : tiles[Math.min(selection.index, tiles.length - 1)]);
  const frames = useMemo(() => {
    if (!active?.review_stack_id) return [];
    const members = stacks.get(active.review_stack_id) ?? [];
    if (members.length <= 1) return members;
    const rep = members.find(f => f.review_stack_representative) ?? members[0];
    return [rep, ...members.filter(f => f.id !== rep.id)];
  }, [active?.review_stack_id, stacks]);
  const tileIndex = useCallback((photo: PhotoItem) => {
    if (grouped && photo.review_stack_id) {
      return tiles.findIndex(tile => tile.review_stack_id === photo.review_stack_id);
    }
    return tiles.indexOf(photo);
  }, [tiles, grouped]);
  const index = active ? tileIndex(active) : -1;
  const loupeIndex = active ? loupeSequence.indexOf(active) : -1;
  const frameIndex = active ? frames.indexOf(active) : -1;
  const select = useCallback((photo: PhotoItem) => {
    setSelection({ id: photo.id, index: tileIndex(photo), order: loupeSequence });
  }, [tileIndex, loupeSequence]);

  useLayoutEffect(() => {
    if (modal?.kind === 'loupe' && active && active.id !== selection.id) select(active);
  }, [modal, active, selection.id, select]);

  function showQueue(name: string | null, queue: Tier) {
    setFolder(name);
    setTier(queue);
    setSelection({ id: '', index: 0, order: [] });
    if (sheet.current) sheet.current.scrollTop = 0;
    if (document.activeElement?.matches('button') && !document.activeElement.matches(':focus-visible')) {
      sheet.current?.focus({ preventScroll: true });
    }
  }

  function chooseVendor(name: string | null) {
    const totals = folderCounts.get(name) ?? emptyCounts;
    showQueue(name, totals[tier] ? tier : firstQueue(totals));
  }

  const openLoupe = useCallback((photo: PhotoItem) => {
    select(photo);
    setInfoOpen(false);
    setModal({ kind: 'loupe', trigger: document.activeElement, photoId: photo.id });
  }, [select]);

  useLayoutEffect(() => {
    if (!active) {
      setInfoOpen(false);
      if (modal?.kind === 'loupe') {
        setModal(null);
        sheet.current?.focus();
      }
    }
    if (focusSelection.current && !modal) {
      selectedTile.current?.focus({ preventScroll: true });
      focusSelection.current = false;
    }
    if (!modal) selectedTile.current?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }, [active?.id, modal, index, grouped, sort, gridCols]);

  function dismiss() {
    const moved = modal?.kind === 'loupe' && modal.photoId !== active?.id;
    if (modal?.kind === 'loupe') setInfoOpen(false);
    setModal(null);
    if (moved || document.activeElement === document.body ||
        (modal?.kind === 'loupe' && !modal.trigger?.isConnected)) {
      (selectedTile.current ?? sheet.current)?.focus({ preventScroll: true });
    }
  }

  function stepTo(next: PhotoItem | undefined) {
    if (!next) return;
    focusSelection.current = !modal;
    select(next);
  }

  function toggleInfo() {
    if (!active) return;
    if (infoOpen && document.activeElement?.closest('.review-drawer')) {
      infoToggle.current?.focus({ preventScroll: true });
    }
    setInfoOpen(value => !value);
  }

  const triageBurst = useCallback((photo: PhotoItem, decision: TriageDecision) => {
    const members = grouped && photo.review_stack_id ? stacks.get(photo.review_stack_id) ?? [] : [];
    if (members.length > 1) saveStack(members, decision);
    else if (statusOf(photo) !== decision) savePhoto(photo, decision);
  }, [grouped, stacks, saveStack, savePhoto]);

  const actions: TriageActions = {
    onTriage: decision => {
      if (!active) return;
      if (modal?.kind === 'loupe' || infoOpen) {
        if (statusOf(active) !== decision) savePhoto(active, decision);
      } else {
        triageBurst(active, decision);
      }
    },
    onTriageStack: decision => {
      if (active) triageBurst(active, decision);
    },
    onStepPhoto: step => stepTo(modal?.kind === 'loupe'
      ? loupeSequence[loupeIndex + step]
      : tiles[index + step]),
    onStepSibling: step => stepTo(frames[frameIndex + step]),
    onToggleInfo: toggleInfo,
  };

  useTriageKeyboard({
    ...actions,
    enabled: !modal,
    onToggleLightbox: () => { if (active) openLoupe(active); },
    onStepRow: direction => {
      if (!grid.current) return;
      // Read the rendered tracks so mobile auto-fill moves by the right number of photos.
      const columns = getComputedStyle(grid.current).gridTemplateColumns.split(' ').length;
      stepTo(tiles[index + direction * columns]);
    },
    onEscape: infoOpen ? toggleInfo : undefined,
  });

  function assign(name: string) {
    const decision = active.override?.decision ??
      (active.effective_tier === 'auto_attributed' ? 'approved' : active.effective_tier);
    if (grouped && frames.length > 1) {
      saveStack(frames, decision, name);
    } else {
      savePhoto(active, decision, name);
    }
  }

  const busy = !!active && pending.has(active.id);
  const stackBusy = busy || frames.some(frame => pending.has(frame.id));
  const notice = unverifiedCount > 0 ? (
    <div className="review-alert" role="alert">
      <CircleAlert size={17} aria-hidden="true" />
      <span>
        The save could not be verified. Reload to check
        {' '}{unverifiedCount === 1 ? 'one photo' : formatPhotoCount(unverifiedCount)} before export.
      </span>
      <button type="button" onClick={retryReconciliation}>Retry reload</button>
    </div>
  ) : error && (
    <div className="review-alert" role="alert">
      <CircleAlert size={17} aria-hidden="true" />
      <span>{error}</span>
      <button type="button" aria-label="Dismiss error" onClick={clearError}>
        <X size={16} aria-hidden="true" />
      </button>
    </div>
  );
  const infoButton = (
    <button type="button" ref={infoToggle} className="review-info-toggle" aria-label="Info" title="Info (I)"
      aria-keyshortcuts="i" aria-pressed={infoOpen} disabled={!active} onClick={toggleInfo}>
      <Info size={19} aria-hidden="true" />
    </button>
  );
  const vendorPicker = active && (
    <VendorPicker names={names} folders={foldersOf(active)} count={frames.length || 1} busy={stackBusy} onAssign={assign} />
  );
  const strip = frames.length > 1 && (
    <BurstStrip frames={frames} active={active} onSelect={select} />
  );
  const loupeStrip = frames.length > 1 && (
    <div className="review-loupe-burst">
      <span className="review-burst-label" role="status">
        Burst {formatNumber(Math.max(0, frameIndex) + 1)} of {formatNumber(frames.length)}
      </span>
      {strip}
    </div>
  );
  const drawer = infoOpen && active && (
    <InfoDrawer photo={active} busy={busy} vendorPicker={vendorPicker} strip={strip}
      inLoupe={modal?.kind === 'loupe'} stackBusy={stackBusy}
      onClose={toggleInfo} onTriage={actions.onTriage}
      onBatch={decision => saveStack(frames, decision)} />
  );
  const otherTier = tierKeys.find(key => key !== tier && tierCounts[key] > 0);
  const heading = folder ?? 'All vendors';
  const preview = modal?.kind === 'loupe' && !infoOpen ? active : null;
  const warning = preview && productWarning(preview);
  const alsoCheck = preview && !warning ? alsoCheckItems(preview) : [];

  return (
    <div className="review-studio">
      <Vendors vendors={vendors} folder={folder} onChoose={chooseVendor}
        grouped={grouped} onGroup={setGrouped} />

      <section className="review-center" aria-label="Contact sheet">
        <header className="review-sheet-heading">
          <div className="review-sheet-toolbar">
            <div className="review-sheet-title">
              <h1 className="review-truncate" title={heading}>{heading}</h1>
              <span role="status">
                {formatPhotoCount(matches.length)}
                {hiddenCount > 0 && (
                  <> ({formatNumber(hiddenCount)} burst {hiddenCount === 1 ? 'photo' : 'photos'} hidden)</>
                )}
              </span>
            </div>
            <label className="review-sort" htmlFor={sortId}>
              Sort by
              <select id={sortId} value={sort} onChange={event => setSort(event.target.value as Sort)}>
                {Object.entries(sortLabels).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
              </select>
            </label>
            <label className="review-size" htmlFor={sizeId}>
              <span>Thumbnail size</span>
              <input id={sizeId} type="range" min="2" max="6" step="1" value={gridCols}
                aria-label="Thumbnail size"
                aria-valuetext={gridCols + ' photos per row'} title={gridCols + ' photos per row'}
                onChange={event => setGridCols(event.currentTarget.valueAsNumber)} />
            </label>
            {modal?.kind !== 'loupe' && infoButton}
            <button type="button" className="review-primary" disabled={pending.size > 0}
              onClick={event => { event.currentTarget.focus(); setModal({ kind: 'export' }); }}>
              Export folders
            </button>
          </div>
          <div className="review-triage-tabs" role="group" aria-label="Triage">
            {tierKeys.map(value => (
              <button key={value} type="button" aria-pressed={tier === value}
                onClick={() => showQueue(folder, value)}>
                {tiers[value]} <span>{formatNumber(tierCounts[value])}</span>
              </button>
            ))}
          </div>
        </header>
        {modal?.kind !== 'loupe' && notice}
        <div className="review-content">
          <div className="review-sheet" ref={sheet} tabIndex={-1}>
            {tiles.length ? (
              <div className="review-grid" ref={grid} style={{ '--grid-cols': gridCols } as CSSProperties}>
                {tiles.map((tile, i) => {
                  const selected = i === index;
                  const photo = selected ? active : tile;
                  const count = photo.review_stack_id ? stacks.get(photo.review_stack_id)?.length ?? 1 : 1;
                  return (
                    <PhotoTile
                      key={grouped && tile.review_stack_id ? 'stack:' + tile.review_stack_id : 'photo:' + tile.id}
                      photo={photo} selected={selected} count={count} busy={pending.has(photo.id)}
                      buttonRef={selected ? selectedTile : undefined}
                      onOpen={openLoupe} onTriage={triageBurst}
                    />
                  );
                })}
              </div>
            ) : (
              <div className="review-empty">
                <h2>{tier === 'needs_review' ? 'No photos to review' : 'No photos in ' + tiers[tier]}</h2>
                {otherTier ? (
                  <button type="button" onClick={() => showQueue(folder, otherTier)}>View {tiers[otherTier]}</button>
                ) : folder && (
                  <button type="button" onClick={() => chooseVendor(null)}>All vendors</button>
                )}
              </div>
            )}
          </div>
          {modal?.kind !== 'loupe' && drawer}
        </div>
      </section>

      {modal?.kind === 'loupe' && active && (
        <LoupeDialog photo={active} index={Math.max(0, loupeIndex)} count={loupeSequence.length}
          actions={actions} onDismiss={dismiss} vendorPicker={vendorPicker}
          infoButton={infoButton} strip={loupeStrip}
          notice={<>
            {notice}
            {warning && (
              <div className="review-alert review-product-warning" role="status">
                <CircleAlert size={17} aria-hidden="true" />
                <span>{warning}</span>
              </div>
            )}
            {alsoCheck.length > 0 && (
              <div className="review-alert review-also-check" role="status">
                <Info size={17} aria-hidden="true" />
                <span>Also check: {alsoCheck.map(item => item.sponsor).join(', ')}</span>
              </div>
            )}
          </>}
          decisions={(
            <>
              <DecisionButtons photo={active} variant="lightbox" busy={busy} onTriage={actions.onTriage} />
              {grouped && frames.length > 1 && (
                <>
                  <span className="review-action-divider" aria-hidden="true" />
                  <div className="review-decisions review-decisions-lightbox">
                    <button type="button" disabled={stackBusy} aria-keyshortcuts="Shift+K"
                      onClick={() => saveStack(frames, 'approved')}>
                      Keep all {formatNumber(frames.length)} <kbd>⇧K</kbd>
                    </button>
                    <button type="button" disabled={stackBusy} aria-keyshortcuts="Shift+R"
                      onClick={() => saveStack(frames, 'rejected')}>
                      Reject all {formatNumber(frames.length)} <kbd>⇧R</kbd>
                    </button>
                  </div>
                </>
              )}
            </>
          )}>
          {drawer}
        </LoupeDialog>
      )}
      {modal?.kind === 'export' && (
        <ExportDialog runId={manifest.run_id} onDismiss={dismiss} />
      )}
    </div>
  );
}

interface VendorsProps {
  vendors: Vendor[];
  folder: string | null;
  onChoose: (name: string | null) => void;
  grouped: boolean;
  onGroup: (value: boolean) => void;
}

function Vendors({ vendors, folder, onChoose, grouped, onGroup }: VendorsProps) {
  const id = useId();
  const visible = vendors.filter(({ counts }) => counts.ready + counts.needs_review > 0);
  const empty = vendors.filter(({ counts }) => counts.ready + counts.needs_review === 0);

  function vendorRow({ name, counts }: Vendor) {
    const ready = formatNumber(counts.ready);
    const review = formatNumber(counts.needs_review);
    return (
      <button key={name} type="button" className="review-folder-row" aria-pressed={folder === name}
        aria-label={`${name}, ${ready} ready, ${review} to review`}
        title={name} onClick={() => onChoose(name)}>
        <span className="review-vendor-name">{name}</span>
        <span className={counts.ready > 0 ? 'review-ready' : undefined}>{ready}</span>
        <span>{review}</span>
      </button>
    );
  }

  return (
    <aside className="review-filters" aria-label="Vendors">
      <div className="review-rail-heading">
        <h2>Vendors</h2>
        <button type="button" onClick={() => onChoose(null)} aria-pressed={folder === null}>All vendors</button>
      </div>
      <div className="review-filter-list">
        <div className="review-folder-row review-folder-columns">
          <span>Vendor</span><span>Ready</span><span>Review</span>
        </div>
        {visible.map(vendorRow)}
        {empty.length > 0 && (
          <details>
            <summary>No photos ({formatNumber(empty.length)})</summary>
            {empty.map(vendorRow)}
          </details>
        )}
      </div>
      <div className="review-field review-mobile">
        <label htmlFor={id + '-folder'}>Vendor</label>
        <select id={id + '-folder'} value={folder ?? ''} onChange={event => onChoose(event.target.value || null)}>
          <option value="">All vendors</option>
          {visible.map(({ name, counts }) => (
            <option key={name} value={name}>
              {name} ({formatNumber(counts.ready)} ready, {formatNumber(counts.needs_review)} review)
            </option>
          ))}
          {empty.length > 0 && (
            <optgroup label={'No photos (' + formatNumber(empty.length) + ')'}>
              {empty.map(({ name }) => <option key={name} value={name}>{name}</option>)}
            </optgroup>
          )}
        </select>
      </div>
      <div className="review-filter-settings">
        <label>
          <input type="checkbox" checked={grouped} onChange={event => onGroup(event.target.checked)} />
          Group bursts
        </label>
      </div>
    </aside>
  );
}

interface DecisionProps {
  photo: PhotoItem;
  variant: 'tile' | 'drawer' | 'lightbox';
  busy: boolean;
  onTriage: TriageActions['onTriage'];
  tabIndex?: number;
  count?: number;
}

function DecisionButtons({ photo, variant, busy, onTriage, tabIndex, count = 1 }: DecisionProps) {
  const tier = tierOf(photo);
  const restore = tier === 'rejected';
  const positive = restore ? 'Restore' : 'Keep';
  const tile = variant === 'tile';
  const burst = tile && count > 1;
  const shortcutsActive = !tile || tabIndex === 0;
  const keepLabel = burst ? `${positive} burst (${formatNumber(count)})` : positive;
  const rejectLabel = burst ? `Reject burst (${formatNumber(count)})` : 'Reject';

  function decide(event: React.MouseEvent<HTMLButtonElement>, decision: TriageDecision) {
    if (tile) event.stopPropagation();
    onTriage(decision);
  }

  return (
    <div className={'review-decisions review-decisions-' + variant}>
      {(!tile || tier !== 'ready') && (
        <button type="button" disabled={busy || statusOf(photo) === 'approved'} tabIndex={tabIndex}
          aria-label={tile ? (burst ? `${keepLabel} for ${photo.filename}` : `${positive} ${photo.filename}`) : positive}
          title={tile ? keepLabel : undefined}
          aria-keyshortcuts={shortcutsActive ? 'k a 1' : undefined} onClick={event => decide(event, 'approved')}>
          {variant !== 'lightbox' && <Check size={17} aria-hidden="true" />}
          {!tile && positive}
          {variant === 'lightbox' && <kbd>K</kbd>}
        </button>
      )}
      {!restore && (
        <button type="button" disabled={busy} tabIndex={tabIndex}
          aria-label={tile ? (burst ? `${rejectLabel} for ${photo.filename}` : `Reject ${photo.filename}`) : 'Reject'}
          title={tile ? rejectLabel : undefined}
          aria-keyshortcuts={shortcutsActive ? 'r 2' : undefined} onClick={event => decide(event, 'rejected')}>
          {variant !== 'lightbox' && <X size={17} aria-hidden="true" />}
          {!tile && 'Reject'}
          {variant === 'lightbox' && <kbd>R</kbd>}
        </button>
      )}
    </div>
  );
}

function Thumbnail({ photo }: { photo: PhotoItem }) {
  const [failed, setFailed] = useState<string>();
  return photo.file_exists && photo.thumb_url !== failed
    ? <img src={photo.thumb_url} alt="" loading="lazy" decoding="async" onError={() => setFailed(photo.thumb_url)} />
    : <span>Preview unavailable</span>;
}

interface PhotoTileProps {
  photo: PhotoItem;
  count: number;
  selected: boolean;
  busy: boolean;
  buttonRef?: React.Ref<HTMLButtonElement>;
  onOpen: (photo: PhotoItem) => void;
  onTriage: (photo: PhotoItem, decision: TriageDecision) => void;
}

const PhotoTile = memo(function PhotoTile({
  photo, count, selected, busy, buttonRef, onOpen, onTriage,
}: PhotoTileProps) {
  const tabIndex = selected ? 0 : -1;
  const burstLabel = count > 1 ? ', burst of ' + formatPhotoCount(count) : '';
  const warning = productWarning(photo);
  const alsoCheck = alsoCheckItems(photo);
  return (
    <article className="review-tile" aria-busy={busy}>
      <button type="button" className="review-pick" ref={buttonRef} tabIndex={tabIndex}
        aria-label={photo.filename + ', ' + statusLabels[statusOf(photo)] + burstLabel + (warning ? '. ' + warning : '')}
        aria-haspopup="dialog" aria-current={selected} aria-keyshortcuts="Space Enter"
        onClick={event => {
          event.currentTarget.focus({ preventScroll: true });
          onOpen(photo);
        }}>
        <span className="review-frame">
          <Thumbnail photo={photo} />
          {warning && (
            <span className="review-brand-flag" title={warning}>
              <CircleAlert size={14} aria-hidden="true" /> Check brand
            </span>
          )}
          {!warning && alsoCheck.length > 0 && (
            <span className="review-brand-flag review-also-check-flag"
              title={'Also check: ' + alsoCheck.map(item => item.sponsor).join(', ')}>
              <Info size={14} aria-hidden="true" /> +{alsoCheck[0].sponsor}
            </span>
          )}
        </span>
        <span className="review-caption">
          <span className="review-truncate" title={photo.filename}>{photo.filename}</span>
          {count > 1 && (
            <span className="review-stack-count"><Layers size={14} aria-hidden="true" /> {formatNumber(count)}</span>
          )}
        </span>
      </button>
      <DecisionButtons variant="tile" busy={busy} photo={photo} tabIndex={tabIndex} count={count}
        onTriage={decision => onTriage(photo, decision)} />
    </article>
  );
});

function BurstStrip({ frames, active, onSelect }: {
  frames: PhotoItem[];
  active: PhotoItem;
  onSelect: (frame: PhotoItem) => void;
}) {
  const activeFrame = useRef<HTMLButtonElement>(null);
  useLayoutEffect(() => {
    const frame = activeFrame.current;
    const strip = frame?.parentElement;
    if (frame && strip && strip.scrollWidth > strip.clientWidth) {
      strip.scrollLeft = frame.offsetLeft - (strip.clientWidth - frame.offsetWidth) / 2;
    }
  }, [active.id, frames]);

  return (
    <div className="review-strip" role="group" aria-label="Burst shots">
      {frames.map(frame => (
        <button type="button" key={frame.id} aria-pressed={frame.id === active.id}
          ref={frame.id === active.id ? activeFrame : undefined}
          aria-label={'Select ' + frame.filename} title={frame.filename}
          onClick={() => onSelect(frame)}>
          <Thumbnail photo={frame} />
        </button>
      ))}
    </div>
  );
}

function VendorPicker({ names, folders, count, busy, onAssign }: {
  count: number;
  names: string[];
  folders: string[];
  busy: boolean;
  onAssign: (name: string) => void;
}) {
  const id = useId();
  const assigned = folders.length === 1 && names.includes(folders[0]) && count === 1;
  return (
    <div className="review-field review-vendor-picker">
      <label htmlFor={id}>Vendor{count > 1 && ` (all ${formatNumber(count)} frames)`}</label>
      <select id={id} value={assigned ? folders[0] : ''} disabled={busy}
        onChange={event => onAssign(event.target.value)}>
        {!assigned && <option value="" disabled>{folders.join(' + ')}</option>}
        {names.map(name => <option key={name} value={name}>{name}</option>)}
      </select>
    </div>
  );
}

interface InfoDrawerProps {
  photo: PhotoItem;
  inLoupe: boolean;
  busy: boolean;
  stackBusy: boolean;
  vendorPicker: React.ReactNode;
  strip: React.ReactNode;
  onClose: () => void;
  onTriage: TriageActions['onTriage'];
  onBatch: (decision: TriageDecision) => void;
}

function InfoDrawer({
  photo, inLoupe, busy, stackBusy, vendorPicker, strip, onClose, onTriage, onBatch,
}: InfoDrawerProps) {
  const drawer = useRef<HTMLElement>(null);
  const warning = productWarning(photo);
  const alsoCheck = alsoCheckItems(photo);
  const folders = foldersOf(photo);
  useLayoutEffect(() => {
    drawer.current?.focus({ preventScroll: true });
  }, []);

  const evidence = photo.evidence?.trim();
  const deferredRecheck = photo.meta_source === 'recheck_review';
  const productMatch = photo.product_match_z != null;
  const signals = [
    ['Routing score', photo.meta_prob?.toFixed(4)],
    ['Routing source', deferredRecheck ? 'recheck_review (deferred recheck)' : photo.meta_source],
    ['Crop source', photo.crop_source],
    ['Confidence', photo.confidence],
    ['Corroborated', photo.corroborated ? 'Yes' : 'No'],
    ['Host filter', photo.host_guard_triggered ? 'Yes' : 'No'],
    ['Visual rescue', photo.vgr_used ? 'Yes' : 'No'],
    ['Rep face similarity', photo.rep_face_sim?.toFixed(3)],
  ];
  if (photo.product_match_z != null) {
    signals.push(['Product match z', photo.product_match_z.toFixed(2)]);
  }
  return (
    <aside ref={drawer} className="review-drawer" aria-label="Photo info" tabIndex={-1}>
      <header>
        <h2>Info</h2>
        <button type="button" aria-label="Close info" onClick={onClose}><X size={18} aria-hidden="true" /></button>
      </header>
      <div className="review-details">
        <div aria-live="polite" aria-atomic="true">
          <h3>{photo.filename}</h3>
          <span className="review-status">{statusLabels[statusOf(photo)]}</span>
        </div>
        {warning && (
          <section className="review-product-warning" role="status">
            <h3><CircleAlert size={16} aria-hidden="true" /> Check brand</h3>
            <p>{warning} Verify the sponsor before keeping this photo.</p>
          </section>
        )}
        {alsoCheck.length > 0 && (
          <section className="review-also-check" role="status">
            <h3><Info size={16} aria-hidden="true" /> Also check</h3>
            <div className="review-also-check-chips">
              {alsoCheck.map(item => (
                <span key={item.sponsor} className="review-also-check-chip"
                  title={`z=${item.z}` + (item.cos != null ? `, cos=${item.cos}` : '')}>
                  {item.sponsor}
                  {item.cos != null && <span>{formatPercent(item.cos)}</span>}
                </span>
              ))}
            </div>
            <p>Another product reference matched here. Keeping the current Ready folder.</p>
          </section>
        )}
        <section>
          <h3>Why it matched</h3>
          {evidence && <p>{evidence}</p>}
          {productMatch && <p>Matched a product in your reference photos</p>}
          {!evidence && !productMatch && <p>No match explanation was recorded for this photo.</p>}
        </section>
        {!inLoupe && vendorPicker}
        {folders.length > 1 && (
          <section>
            <h3>Assigned vendors</h3>
            <p>Keep includes this photo in each listed folder on export. Select one vendor above to narrow it.</p>
            <dl className="review-assigned-list">
              {folders.map(name => (
                <div key={name}>
                  <dt>{name}</dt>
                  <dd title="Routing score">{photo.primary_scores?.[name]?.toFixed(4) ?? 'Unscored'}</dd>
                </div>
              ))}
            </dl>
          </section>
        )}
        {!inLoupe && <DecisionButtons photo={photo} busy={busy} variant="drawer" onTriage={onTriage} />}
        {strip && (
          <section className="review-burst">
            <h3>Burst shots</h3>
            {!inLoupe && strip}
            <div className="review-batch">
              <button type="button" disabled={stackBusy} onClick={() => onBatch('approved')}>Keep all</button>
              <button type="button" disabled={stackBusy} onClick={() => onBatch('rejected')}>Reject all</button>
            </div>
          </section>
        )}
        <details>
          <summary>Technical details</summary>
          <dl>
            {signals.map(([label, value]) => (
              <div key={label}><dt>{label}</dt><dd>{value ?? 'Unknown'}</dd></div>
            ))}
          </dl>
        </details>
      </div>
    </aside>
  );
}
