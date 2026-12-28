import { useLayoutEffect, useRef, type MouseEvent, type PointerEvent as ReactPointerEvent } from 'react';
import { isReferenceKind, type ReferencePosition, type ReferenceTarget, type SponsorRow } from '../vendorRows';

const holdDelay = 220;
const moveThreshold = 5;

export function useReferenceDrag(rows: SponsorRow[], onMove: (from: ReferencePosition, to: ReferenceTarget) => void) {
  const cancel = useRef<() => void>(undefined);
  const suppressClick = useRef(false);
  useLayoutEffect(() => () => cancel.current?.(), [rows]);

  function start(event: ReactPointerEvent<HTMLButtonElement>, from: ReferencePosition) {
    if (!event.isPrimary || event.button !== 0 || cancel.current) return;
    const fromKind = rows.find(row => row.id === from.rowId)?.assets[from.index]?.kind;
    if (!fromKind) return;
    const button = event.currentTarget;
    const workspace = button.closest<HTMLElement>('.setup-scroll');
    if (!workspace) return;
    const { pointerId, clientX: startX, clientY: startY } = event;
    const listeners = new AbortController();
    const options = { signal: listeners.signal };
    let x = startX;
    let y = startY;
    let frame = 0;
    let moved = false;
    let ghost: HTMLImageElement | undefined;
    let target: HTMLElement | null = null;

    function pointAtRow(): ReferenceTarget | undefined {
      const hit = document.elementFromPoint(x, y);
      let zone = hit?.closest<HTMLElement>('[data-vendor-id]') ?? null;
      // Preserve kind when dropping onto another collapsed vendor row's Logos cell.
      if (zone?.tagName === 'TD' && zone.dataset.vendorId !== from.rowId) {
        zone = zone.closest<HTMLElement>('tr[data-vendor-id]') ?? zone;
      }
      const rowId = zone?.dataset.vendorId;
      const rawKind = zone?.dataset.referenceKind;
      const kind = isReferenceKind(rawKind) ? rawKind : undefined;
      const noop = !rowId || (rowId === from.rowId && (kind ?? fromKind) === fromKind);
      const nextTarget = noop ? null : zone;
      if (target !== nextTarget) target?.removeAttribute('data-drop-target');
      target = nextTarget;
      if (!nextTarget || !rowId) return;
      nextTarget.dataset.dropTarget = 'true';
      return { rowId, kind };
    }

    function track() {
      frame = 0;
      if (!ghost || !workspace) return;
      ghost.style.transform = `translate3d(${x - startX}px, ${y - startY}px, 0)`;
      pointAtRow();
      if (!moved) return;
      const gallery = target?.closest<HTMLElement>('.matrix-gallery')
        ?? document.elementFromPoint(x, y)?.closest<HTMLElement>('.matrix-gallery');
      const scroll = gallery && gallery.scrollHeight > gallery.clientHeight ? gallery : workspace;
      const bounds = scroll.getBoundingClientRect();
      const edge = scroll === workspace ? 48 : 24;
      const dy = Math.min(0, y - bounds.top - edge) + Math.max(0, y - bounds.bottom + edge);
      if (!dy) return;
      const before = scroll.scrollTop;
      scroll.scrollTop += Math.sign(dy) * Math.min(16, Math.ceil(Math.abs(dy) / 3));
      if (before !== scroll.scrollTop) frame = requestAnimationFrame(track);
    }

    function lift() {
      if (ghost) return;
      const img = button.querySelector('img');
      if (!img) return;
      const clone = img.cloneNode();
      if (!(clone instanceof HTMLImageElement)) return;
      suppressClick.current = true;
      const rect = button.getBoundingClientRect();
      ghost = clone;
      ghost.className = 'reference-ghost';
      ghost.loading = 'eager';
      ghost.alt = '';
      ghost.style.left = rect.left + 'px';
      ghost.style.top = rect.top + 'px';
      document.body.append(ghost);
      button.dataset.lifted = 'true';
      frame = requestAnimationFrame(track);
    }

    function move(e: PointerEvent) {
      if (e.pointerId !== pointerId) return;
      x = e.clientX;
      y = e.clientY;
      moved ||= Math.hypot(x - startX, y - startY) >= moveThreshold;
      if (moved) lift();
      if (ghost && !frame) frame = requestAnimationFrame(track);
    }

    function finish(e?: PointerEvent) {
      if (e && e.pointerId !== pointerId) return;
      const drop = e?.type === 'pointerup' && ghost && moved;
      if (e) {
        x = e.clientX;
        y = e.clientY;
      }
      const to = drop ? pointAtRow() : undefined;
      listeners.abort();
      window.clearTimeout(timer);
      cancelAnimationFrame(frame);
      ghost?.remove();
      delete button.dataset.lifted;
      target?.removeAttribute('data-drop-target');
      cancel.current = undefined;
      if (button.hasPointerCapture(pointerId)) button.releasePointerCapture(pointerId);
      if (to) onMove(from, to);
    }

    suppressClick.current = false;
    cancel.current = () => finish();
    const timer = window.setTimeout(lift, holdDelay);
    button.setPointerCapture(pointerId);
    button.addEventListener('pointermove', move, options);
    button.addEventListener('pointerup', finish, options);
    button.addEventListener('pointercancel', finish, options);
    button.addEventListener('lostpointercapture', finish, options);
    window.addEventListener('blur', cancel.current, options);
    window.addEventListener('keydown', e => {
      if (e.key === 'Escape') finish();
    }, options);
  }

  return (from: ReferencePosition, onPreview: () => void) => ({
    onPointerDown: (event: ReactPointerEvent<HTMLButtonElement>) => start(event, from),
    onContextMenu: (event: MouseEvent) => event.preventDefault(),
    onClick(event: MouseEvent) {
      if (!event.detail || !suppressClick.current) onPreview();
    },
  });
}
