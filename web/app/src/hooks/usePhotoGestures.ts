import { useLayoutEffect, useRef, useState, type PointerEvent } from 'react';

export function wheelZoomFactor(event: WheelEvent, pageHeight: number) {
  const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? pageHeight : 1;
  return Math.exp(-event.deltaY * unit * 0.0025);
}

interface PhotoGestures {
  photoId: string;
  disabled: boolean;
  zoomed: boolean;
  onPan: (dx: number, dy: number) => void;
  onTap: (event: PointerEvent<HTMLDivElement>) => void;
}

// Both previews capture a single pointer. Each view owns its zoom target and pan bounds.
export function usePhotoGestures({ photoId, disabled, zoomed, onPan, onTap }: PhotoGestures) {
  const drag = useRef<{ id: number; x: number; y: number; moved: boolean } | null>(null);
  const [dragging, setDragging] = useState(false);

  useLayoutEffect(() => {
    drag.current = null;
    setDragging(false);
  }, [photoId]);

  function start(event: PointerEvent<HTMLDivElement>) {
    if (!event.isPrimary || event.button !== 0 || disabled) return;
    if (event.currentTarget.tabIndex >= 0) event.currentTarget.focus({ preventScroll: true });
    event.currentTarget.setPointerCapture(event.pointerId);
    drag.current = { id: event.pointerId, x: event.clientX, y: event.clientY, moved: false };
    setDragging(zoomed);
  }

  function move(event: PointerEvent<HTMLDivElement>) {
    const pointer = drag.current;
    if (!pointer || pointer.id !== event.pointerId) return;
    const dx = event.clientX - pointer.x;
    const dy = event.clientY - pointer.y;
    if (!pointer.moved && Math.hypot(dx, dy) < 3) return;
    pointer.moved = true;
    pointer.x = event.clientX;
    pointer.y = event.clientY;
    if (zoomed) onPan(dx, dy);
  }

  function finish(event: PointerEvent<HTMLDivElement>) {
    const pointer = drag.current;
    if (!pointer || pointer.id !== event.pointerId) return;
    drag.current = null;
    setDragging(false);
    if (event.type === 'pointerup' && !pointer.moved &&
        Math.hypot(event.clientX - pointer.x, event.clientY - pointer.y) < 3) {
      onTap(event);
    }
  }

  return {
    dragging,
    gestures: {
      onPointerDown: start, onPointerMove: move, onPointerUp: finish,
      onPointerCancel: finish, onLostPointerCapture: finish,
    },
  };
}
