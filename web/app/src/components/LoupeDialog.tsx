import { useCallback, useLayoutEffect, useRef, useState, type ReactNode } from 'react';
import { ChevronLeft, ChevronRight, Minus, Plus, X } from 'lucide-react';
import { formatNumber, formatPercent } from '../format';
import { usePhotoGestures, wheelZoomFactor } from '../hooks/usePhotoGestures';
import { useReviewDialog } from '../hooks/useReviewDialog';
import { useTriageKeyboard, type PhotoActions } from '../hooks/useTriageKeyboard';
import type { PhotoItem } from '../types';

type Point = { x: number; y: number };

function clamp(value: number, min: number, max: number) {
  return Math.max(min, Math.min(max, value));
}

function usePhotoZoom(photoId: string, unavailable: boolean) {
  const viewport = useRef<HTMLDivElement>(null);
  const image = useRef<HTMLImageElement>(null);
  const [scale, setScale] = useState(1);
  const view = useRef({ scale: 1, offset: { x: 0, y: 0 } });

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
    view.current = { scale: 1, offset: { x: 0, y: 0 } };
    setScale(1);
    const pane = viewport.current!;
    function wheel(event: WheelEvent) {
      event.preventDefault();
      zoomTo(view.current.scale * wheelZoomFactor(event, pane.clientHeight), event);
    }
    const observer = new ResizeObserver(() => apply(view.current.scale, view.current.offset));
    observer.observe(pane);
    pane.addEventListener('wheel', wheel, { passive: false });
    return () => {
      observer.disconnect();
      pane.removeEventListener('wheel', wheel);
    };
  }, [photoId, apply, zoomTo]);

  const { dragging, gestures } = usePhotoGestures({
    photoId, disabled: unavailable, zoomed: scale > 1,
    onPan(dx, dy) {
      const { scale, offset } = view.current;
      apply(scale, { x: offset.x + dx, y: offset.y + dy });
    },
    onTap: event => zoomTo(view.current.scale > 1 ? 1 : 2.2, event),
  });

  return {
    viewport, image, scale, dragging, gestures,
    onZoom: (direction: -1 | 0 | 1) => zoomTo(direction === 0 ? 1 : view.current.scale + direction * 0.25),
  };
}

interface LoupeDialogProps {
  photo: Pick<PhotoItem, 'id' | 'filename' | 'file_exists' | 'full_url'>;
  index: number;
  count: number;
  actions: PhotoActions;
  onDismiss: () => void;
  vendorPicker: ReactNode;
  infoButton?: ReactNode;
  decisions: ReactNode;
  transparentBackdrop?: boolean;
  strip?: ReactNode;
  notice?: ReactNode;
  children?: ReactNode;
}

export function LoupeDialog({
  photo, index, count, actions, onDismiss, vendorPicker, infoButton, decisions, transparentBackdrop, strip, notice, children,
}: LoupeDialogProps) {
  const [failedUrl, setFailedUrl] = useState<string | null>(null);
  const [retryKey, setRetryKey] = useState(0);
  const imageKey = `${photo.id}:${retryKey}`;
  const loadFailed = failedUrl === photo.full_url;
  const unavailable = !photo.file_exists || loadFailed;
  const { viewport, image, scale, dragging, onZoom, gestures } = usePhotoZoom(imageKey, unavailable);
  const { props, close, focusPreview } = useReviewDialog(onDismiss, viewport);
  useTriageKeyboard({ ...actions, onToggleLightbox: close, onZoom });

  return (
    <dialog {...props} className="review-dialog review-loupe" aria-label="Photo lightbox">
      <header className="review-loupe-toolbar">
        <div className="review-loupe-title" aria-live="polite" aria-atomic="true">
          <h2 className="review-truncate" title={photo.filename}>{photo.filename}</h2>
          <span className="review-loupe-position">{formatNumber(index + 1)} / {formatNumber(count)}</span>
        </div>
        {vendorPicker}
        <div className="review-zoom" role="group" aria-label="Zoom" onClick={focusPreview}>
          <button type="button" aria-label="Zoom out" aria-keyshortcuts="-" disabled={unavailable || scale <= 1}
            onClick={() => onZoom(-1)}><Minus size={18} aria-hidden="true" /></button>
          <span className="review-zoom-level">{formatPercent(scale)}</span>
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
            data-transparent-backdrop={transparentBackdrop ? 'true' : undefined}
            {...gestures}>
            {!photo.file_exists ? (
              <p className="review-loupe-error" role="status">Original file not found. Check the album folder.</p>
            ) : loadFailed ? (
              <div className="review-loupe-error">
                <p role="status">Could not load the full photo.</p>
                <button type="button" onClick={() => {
                  setFailedUrl(null);
                  setRetryKey(key => key + 1);
                }}>Retry photo</button>
              </div>
            ) : (
              <img key={imageKey} ref={image} src={photo.full_url} alt={photo.filename}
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
