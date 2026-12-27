export function formatPercent(value: number) {
  return Math.round(value * 100) + '%';
}

export function formatPhotoCount(count: number, formatter?: Intl.NumberFormat) {
  const value = formatter ? formatter.format(count) : count;
  return value + (count === 1 ? ' photo' : ' photos');
}

export function errorMessage(reason: unknown, fallback = 'The local sorter did not respond.') {
  return reason instanceof Error ? reason.message : fallback;
}
