import { useLayoutEffect, useRef, type RefObject } from 'react';

export function useReviewDialog(onDismiss: () => void, preview?: RefObject<HTMLElement | null>) {
  const ref = useRef<HTMLDialogElement>(null);

  useLayoutEffect(() => {
    const dialog = ref.current!;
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
    if (!ref.current?.open) onDismiss();
  }

  function focusPreview(event: React.MouseEvent) {
    if (ref.current?.open && event.detail && event.target instanceof Element && event.target.closest('button')) {
      preview?.current?.focus({ preventScroll: true });
    }
  }

  return {
    props: { ref, onClose, closedby: 'any' as const },
    close: () => ref.current?.close(),
    focusPreview,
  };
}
