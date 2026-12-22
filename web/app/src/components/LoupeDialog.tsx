import { useCallback, useLayoutEffect, useRef, useState, type PointerEvent as ReactPointerEvent, type ReactNode } from 'react';
import { ChevronLeft, ChevronRight, Minus, Plus, X } from 'lucide-react';
import { useTriageKeyboard, type TriageActions } from '../hooks/useTriageKeyboard';
import type { PhotoItem } from '../types';

// Both review dialogs mount on demand. Keep native focus return and Escape handling.
export function useReviewDialog(onDismiss: () => void) {
  const ref = useRef<HTMLDialogElement>(null);

  useLayoutEffect(() => {
    const dialog = ref.current!;
    // React's autoFocus runs while a newly mounted dialog is still hidden.
    const initial = dialog.querySelector<HTMLElement>('[data-initial-focus]');
    if (initial) initial.autofocus = true;
    dialog.returnValue = '';
    dialog.showModal();

    let pointer: number | null = null;
    function outside(event: PointerEvent) {
      if (event.target !== ref.current) return false;
      const { left, right, top, bottom } = dialog.getBoundingClientRect();
      return event.clientX < left || event.clientX > right ||
        event.clientY < top || event.clientY > bottom;
    }
    function down(event: PointerEvent) {
      pointer = event.button === 0 && outside(event) ? event.pointerId : null;
    }
    function up(event: PointerEvent) {
      if (pointer === event.pointerId && outside(event)) dialog.close();
      pointer = null;
    }
    function cancel() {
      pointer = null;
    }
    if (!('closedBy' in HTMLDialogElement.prototype)) {
      dialog.addEventListener('pointerdown', down);
      dialog.addEventListener('pointerup', up);
      dialog.addEventListener('pointercancel', cancel);
    }
    return () => {
      dialog.removeEventListener('pointerdown', down);
      dialog.removeEventListener('pointerup', up);
      dialog.removeEventListener('pointercancel', cancel);
      dialog.close();
    };
  }, []);

  function onClose() {
    // A StrictMode remount can reopen the dialog before the queued close event.
    if (!ref.current?.open) onDismiss();
  }
  return { ref, onClose };
}

type Point = { x: number; y: number };

function clamp(value: number, min: number, max: number) {
  return Math.max(min, Math.min(max, value));
}

function usePhotoZoom(photoId: string) {
  const viewport = useRef<HTMLDivElement>(null);
  const image = useRef<HTMLImageElement>(null);
  const [scale, setScale] = useState(1);
  const view = useRef({ scale: 1, offset: { x: 0, y: 0 } });
  const drag = useRef<{ id: number; x: number; y: number; moved: boolean } | null>(null);
  const [dragging, setDragging] = useState(false);

  // Bound the visible image, excluding the letterboxing from object-fit: contain.
  // Translate in screen pixels after scaling so a drag stays under the pointer.
  const apply = useCallback((nextScale: number, offset: Point) => {
    const pane = viewport.current;
    const img = image.current;
    if (!pane || !img) return;
    const width = pane.clientWidth;
    const height = pane.clientHeight;
    const fit = img.naturalWidth && img.naturalHeight
      ? Math.min(width / img.naturalWidth, height / img.naturalHeight) : 0;
    const limitX = Math.max(0, (img.naturalWidth * fit * nextScale - width) / 2);
    const limitY = Math.max(0, (img.naturalHeight * fit * nextScale - height) / 2);
    const x = clamp(offset.x, -limitX, limitX);
    const y = clamp(offset.y, -limitY, limitY);
    img.style.transform = 'translate3d(' + x + 'px, ' + y + 'px, 0) scale(' + nextScale + ')';
    if (nextScale !== view.current.scale) setScale(nextScale);
    view.current = { scale: nextScale, offset: { x, y } };
  }, []);

  const zoomTo = useCallback((requested: number, pointer?: { clientX: number; clientY: number }) => {
    const pane = viewport.current;
    // Accept a quick second click while the full-resolution image is still loading.
    if (!pane || !image.current) return;
    const next = clamp(requested, 1, 4);
    const rect = pane.getBoundingClientRect();
    const x = pointer ? pointer.clientX - rect.left - rect.width / 2 : 0;
    const y = pointer ? pointer.clientY - rect.top - rect.height / 2 : 0;
    const { offset, scale: previous } = view.current;
    const ratio = next / previous;
    // Preserve the point under the cursor across wheel and click zooms.
    apply(next, {
      x: x + (offset.x - x) * ratio,
      y: y + (offset.y - y) * ratio,
    });
  }, [apply]);

  useLayoutEffect(() => {
    drag.current = null;
    setDragging(false);
    view.current = { scale: 1, offset: { x: 0, y: 0 } };
    setScale(1);
    const pane = viewport.current!;
    function wheel(event: WheelEvent) {
      event.preventDefault();
      const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? pane.clientHeight : 1;
      zoomTo(view.current.scale * Math.exp(-event.deltaY * unit * 0.0025), event);
    }
    const observer = new ResizeObserver(() => apply(view.current.scale, view.current.offset));
    observer.observe(pane);
    pane.addEventListener('wheel', wheel, { passive: false });
    return () => {
      observer.disconnect();
      pane.removeEventListener('wheel', wheel);
    };
  }, [photoId, apply, zoomTo]);

  function start(event: ReactPointerEvent<HTMLDivElement>) {
    if (!event.isPrimary || event.button !== 0 || !image.current) return;
    event.currentTarget.focus({ preventScroll: true });
    event.currentTarget.setPointerCapture(event.pointerId);
    drag.current = { id: event.pointerId, x: event.clientX, y: event.clientY, moved: false };
    setDragging(view.current.scale > 1);
  }

  function move(event: ReactPointerEvent<HTMLDivElement>) {
    const pointer = drag.current;
    if (!pointer || pointer.id !== event.pointerId) return;
    const dx = event.clientX - pointer.x;
    const dy = event.clientY - pointer.y;
    if (!pointer.moved && Math.hypot(dx, dy) < 3) return;
    pointer.moved = true;
    pointer.x = event.clientX;
    pointer.y = event.clientY;
    const { scale, offset } = view.current;
    if (scale > 1) apply(scale, { x: offset.x + dx, y: offset.y + dy });
  }

  function finish(event: ReactPointerEvent<HTMLDivElement>) {
    const pointer = drag.current;
    if (!pointer || pointer.id !== event.pointerId) return;
    drag.current = null;
    setDragging(false);
    if (event.type === 'pointerup' && !pointer.moved &&
        Math.hypot(event.clientX - pointer.x, event.clientY - pointer.y) < 3) {
      zoomTo(view.current.scale > 1 ? 1 : 2.2, event);
    }
  }

  return {
    viewport, image, scale, dragging,
    onZoom: (direction: -1 | 0 | 1) => zoomTo(direction === 0 ? 1 : view.current.scale + direction * 0.25),
    onPointerDown: start, onPointerMove: move, onPointerUp: finish,
    onPointerCancel: finish, onLostPointerCapture: finish,
  };
}

interface LoupeDialogProps {
  photo: PhotoItem;
  index: number;
  count: number;
  actions: TriageActions;
  onDismiss: () => void;
  vendorPicker: ReactNode;
  infoButton: ReactNode;
  decisions: ReactNode;
  strip: ReactNode;
  notice: ReactNode;
  children: ReactNode;
}

export function LoupeDialog({
  photo, index, count, actions, onDismiss, vendorPicker, infoButton, decisions, strip, notice, children,
}: LoupeDialogProps) {
  const dialog = useReviewDialog(onDismiss);
  const [failedUrl, setFailedUrl] = useState<string | null>(null);
  const { viewport, image, scale, dragging, onZoom, ...gestures } = usePhotoZoom(photo.id);
  const unavailable = !photo.file_exists || failedUrl === photo.full_url;
  const close = () => dialog.ref.current?.close();
  useTriageKeyboard({ ...actions, onToggleLightbox: close, onZoom });

  // After a pointer action, Space and Enter should operate the photo again.
  // Keyboard users can still tab to a control and activate it natively.
  function focusPreview(event: React.MouseEvent) {
    if (dialog.ref.current?.open && event.detail && event.target instanceof Element && event.target.closest('button')) {
      viewport.current?.focus({ preventScroll: true });
    }
  }

  return (
    <dialog {...dialog} closedby="any" className="review-dialog review-loupe" aria-label="Photo lightbox">
      <header className="review-loupe-toolbar">
        <div className="review-loupe-title" aria-live="polite" aria-atomic="true">
          <h2 className="review-truncate" title={photo.filename}>{photo.filename}</h2>
          <span>{index + 1} / {count}</span>
        </div>
        {vendorPicker}
        <div className="review-zoom" role="group" aria-label="Zoom" onClick={focusPreview}>
          <button type="button" aria-label="Zoom out" aria-keyshortcuts="-" disabled={unavailable || scale <= 1}
            onClick={() => onZoom(-1)}><Minus size={18} aria-hidden="true" /></button>
          <span>{Math.round(scale * 100)}%</span>
          <button type="button" aria-label="Zoom in" aria-keyshortcuts="+ =" disabled={unavailable || scale >= 4}
            onClick={() => onZoom(1)}><Plus size={18} aria-hidden="true" /></button>
          <button type="button" aria-keyshortcuts="0" disabled={unavailable} onClick={() => onZoom(0)}>Fit</button>
        </div>
        {infoButton}
        <button type="button" aria-label="Close lightbox" title="Close (Esc)" onClick={close}>
          <X size={22} aria-hidden="true" />
        </button>
      </header>
      {notice}
      <div className="review-loupe-content">
        <div className="review-loupe-stage" onClick={focusPreview}>
          <div className="review-loupe-viewport" data-initial-focus tabIndex={0} ref={viewport}
            role="region" aria-label="Photo preview" data-zoomed={scale > 1} data-dragging={dragging}
            {...gestures}>
            {unavailable ? <p role="status">Full photo unavailable</p> : (
              <img key={photo.id} ref={image} src={photo.full_url} alt={photo.filename}
                draggable={false} decoding="async" onError={() => setFailedUrl(photo.full_url)} />
            )}
          </div>
          <button type="button" className="review-arrow review-previous" aria-label="Previous photo"
            aria-keyshortcuts="ArrowLeft" disabled={index <= 0} onClick={() => actions.onStepPhoto(-1)}>
            <ChevronLeft size={32} aria-hidden="true" />
          </button>
          <button type="button" className="review-arrow review-next" aria-label="Next photo"
            aria-keyshortcuts="ArrowRight" disabled={index >= count - 1} onClick={() => actions.onStepPhoto(1)}>
            <ChevronRight size={32} aria-hidden="true" />
          </button>
        </div>
        {children}
      </div>
      <footer className="review-loupe-footer" onClick={focusPreview}>
        {strip}
        <div className="review-lightbox-actions" role="group" aria-label="Photo actions">
          <button type="button" aria-keyshortcuts="Escape" onClick={close}>Back <kbd>Esc</kbd></button>
          {decisions}
        </div>
      </footer>
    </dialog>
  );
}
