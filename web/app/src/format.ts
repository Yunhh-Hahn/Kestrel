const integerFormatter = new Intl.NumberFormat('en-US');

export function formatNumber(value: number) {
  return integerFormatter.format(value);
}

export function formatPercent(value: number) {
  return Math.round(value * 100) + '%';
}

// Never round up across threshold boundaries (e.g. 0.499 stays 49% so "Flag >= 50%" never disagrees).
export function formatSimilarity(value: number) {
  return Math.floor(Math.max(0, Math.min(1, value)) * 100 + 1e-9) + '%';
}

export function formatPhotoCount(count: number) {
  return formatNumber(count) + (count === 1 ? ' photo' : ' photos');
}

export function formatRunLabel(label: string) {
  return label.replace(/\s*·\s*/g, ' / ');
}

export function errorMessage(reason: unknown, fallback = 'The local sorter did not respond.') {
  return reason instanceof Error ? reason.message : fallback;
}

export async function copyText(text: string): Promise<boolean> {
  if (window.isSecureContext && navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fall through to execCommand fallback for embedded webviews / restricted contexts.
    }
  }
  const area = document.createElement('textarea');
  const previous = document.activeElement;
  try {
    area.value = text;
    area.setAttribute('readonly', '');
    area.style.position = 'fixed';
    area.style.top = '-9999px';
    area.style.opacity = '0';
    const container = previous?.closest('dialog[open]') ?? document.querySelector('dialog:modal') ?? document.body;
    container.appendChild(area);
    area.focus();
    if (document.activeElement !== area) return false;
    area.select();
    return document.execCommand('copy');
  } catch {
    return false;
  } finally {
    area.remove();
    if (previous instanceof HTMLElement) previous.focus({ preventScroll: true });
  }
}
