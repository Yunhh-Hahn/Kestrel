import type { PhotoItem } from './types';

// Regrouping can move surviving siblings to a different position in the new queue.
export function nextLoupePhoto(previous: PhotoItem[], selectedId: string, current: PhotoItem[]) {
  const remaining = new Map(current.map(photo => [photo.id, photo]));
  const index = previous.findIndex(photo => photo.id === selectedId);
  for (let i = index + 1; i < previous.length; i++) {
    const next = remaining.get(previous[i].id);
    if (next) return next;
  }
  for (let i = index - 1; i >= 0; i--) {
    const prior = remaining.get(previous[i].id);
    if (prior) return prior;
  }
  return current[0];
}
