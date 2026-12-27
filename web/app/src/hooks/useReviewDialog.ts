import { useLayoutEffect, useRef, type RefObject } from 'react';

// Studio dialogs mount on demand. Keep native focus return and Escape handling.
export function useReviewDialog(onDismiss: () => void, preview?: RefObject<HTMLElement | null>) {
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

  // Keep keyboard shortcuts on the photo after a pointer action, while letting
  // keyboard users tab to and activate controls natively.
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
