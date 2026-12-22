import { useEffect } from 'react';
import type { TriageDecision } from '../types';

export interface TriageActions {
  onTriage: (decision: TriageDecision) => void;
  onStepPhoto: (delta: number) => void;
  onStepSibling: (direction: -1 | 1) => void;
  onToggleInfo: () => void;
}

interface Shortcuts extends TriageActions {
  enabled?: boolean;
  onToggleLightbox: () => void;
  onStepRow?: (direction: -1 | 1) => void;
  onZoom?: (direction: -1 | 0 | 1) => void;
  onEscape?: () => void;
}

export function useTriageKeyboard({
  enabled = true, onTriage, onStepPhoto, onStepSibling, onToggleInfo,
  onToggleLightbox, onStepRow, onZoom, onEscape,
}: Shortcuts) {
  useEffect(() => {
    if (!enabled) return;

    function handleKey(event: KeyboardEvent) {
      if (event.defaultPrevented || event.isComposing || event.keyCode === 229) return;
      const target = event.target instanceof Element ? event.target : document.activeElement;
      if (target instanceof HTMLElement && target.isContentEditable) return;
      if (target?.closest('input, textarea, select, [contenteditable]:not([contenteditable="false"])')) return;

      if (event.altKey || event.ctrlKey || event.metaKey) return;
      const key = event.key.toLowerCase();

      if (key === 'enter' || key === ' ') {
        // Keep one native activation for controls, even if triage moves focus.
        if (event.repeat) event.preventDefault();
        if (event.repeat || target?.closest('button, a, summary')) return;
        event.preventDefault();
        onToggleLightbox();
        return;
      }

      const keep = key === 'k' || key === 'a' || key === '1';
      const reject = key === 'r' || key === '2';
      if (keep || reject) {
        event.preventDefault();
        if (!event.repeat) onTriage(keep ? 'approved' : 'rejected');
        return;
      }

      switch (key) {
        case 'i':
          if (!event.repeat) onToggleInfo();
          break;
        case 'arrowleft': onStepPhoto(-1); break;
        case 'arrowright': onStepPhoto(1); break;
        case 'arrowup':
        case 'arrowdown':
          if (!onStepRow) return;
          onStepRow(key === 'arrowup' ? -1 : 1);
          break;
        case ',': onStepSibling(-1); break;
        case '.': onStepSibling(1); break;
        case '+':
        case '=':
        case '-':
        case '0':
          if (!onZoom) return;
          onZoom(key === '0' ? 0 : key === '-' ? -1 : 1);
          break;
        case 'escape':
          if (!onEscape) return; // Native modal dismissal.
          onEscape();
          break;
        default: return;
      }
      event.preventDefault();
    }

    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, [enabled, onTriage, onStepPhoto, onStepSibling, onToggleInfo, onToggleLightbox, onStepRow, onZoom, onEscape]);
}
