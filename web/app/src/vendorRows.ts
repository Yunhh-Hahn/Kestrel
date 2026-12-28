import type { ReferenceAsset, ReferenceKind } from './types';

export interface SponsorRow {
  id: string;
  name: string;
  aliases: string[];
  products: string[];
  wantFolder: boolean;
  assets: ReferenceAsset[];
  pendingLogoMatch: boolean;
}

export function key(value: string) {
  return value.trim().toLowerCase();
}

export function extractJsonPayload(notes: string): string | null {
  const fenced = notes.match(/```(json)?\s*([\s\S]*?)\s*```/i);
  if (fenced?.[1]) return fenced[2];
  const candidate = (fenced?.[2] ?? notes).trim();
  return /^\{\s*["}]/.test(candidate) ? candidate : null;
}

export function mergeTagValues(existing: string[], rawText: string): string[] {
  return appendValues(existing, rawText.split(/[\r\n,;]+/));
}

export function appendValues(existing: string[], additions: string[]) {
  const result = [...existing];
  const seen = new Set(existing.map(key));
  for (const piece of additions) {
    const item = piece.trim();
    const id = key(item);
    if (!item || seen.has(id)) continue;
    seen.add(id);
    result.push(item);
  }
  return result;
}

export function newSponsor(name = ''): SponsorRow {
  return { id: crypto.randomUUID(), name, aliases: [], products: [], wantFolder: true, assets: [], pendingLogoMatch: false };
}

export function isReferenceKind(value: string | undefined): value is ReferenceKind {
  return value === 'logo' || value === 'product' || value === 'booth' || value === 'headshot';
}

export function isBlankRow(row: SponsorRow) {
  return !row.name.trim() && !row.aliases.length && !row.products.length && !row.assets.length && row.wantFolder;
}

export function isUnassigned(row: SponsorRow) {
  return !row.name.trim() && row.assets.length > 0;
}

export function sourceKey(asset: ReferenceAsset) {
  // Older servers include the original hash only in the stored asset path.
  return asset.source_sha256 ?? asset.file;
}

export function assetKey(asset: ReferenceAsset) {
  return asset.kind + sourceKey(asset);
}

function uniqueAssets(incoming: ReferenceAsset[], seen: Set<string>) {
  return incoming.filter(asset => {
    const id = assetKey(asset);
    if (seen.has(id)) return false;
    seen.add(id);
    return true;
  });
}

function mergeAssets(existing: ReferenceAsset[], incoming: ReferenceAsset[]) {
  return existing.concat(uniqueAssets(incoming, new Set(existing.map(assetKey))));
}

export function rowsFromAssets(assets: ReferenceAsset[]) {
  return assets.map(asset => ({ ...newSponsor(), assets: [asset], pendingLogoMatch: true }));
}

// Only run on import, never while someone types or moves images between rows.
// This works in either order, whether the logo or the vendor list arrived first.
export function matchLogos(rows: SponsorRow[], start = 0) {
  const named = rows.filter(row => row.name.trim());
  if (!named.length) return rows;
  const assigned = new Map<string, ReferenceAsset[]>();
  const remaining = rows.filter((row, index) => {
    if (index < start || !row.pendingLogoMatch) return true;
    const [logo] = row.assets;
    if (row.name.trim() || row.assets.length !== 1 || logo.kind !== 'logo' || !logo.logo_text
        || row.aliases.length || row.products.length || !row.wantFolder) return true;
    const text = key(logo.logo_text);
    const matches = named.filter(vendor => [vendor.name, ...vendor.aliases].some(name => key(name) === text));
    if (matches.length !== 1) return true;
    const id = matches[0].id;
    const logos = assigned.get(id) ?? [];
    logos.push(logo);
    assigned.set(id, logos);
    return false;
  });
  return remaining.map(row => {
    const logos = assigned.get(row.id);
    return logos ? { ...row, assets: mergeAssets(row.assets, logos) } : row;
  });
}

export function mergeRows(existing: SponsorRow[], additions: SponsorRow[]) {
  const rows = [...existing];
  const names = new Map<string, number>();
  rows.forEach((row, index) => {
    if (!names.has(key(row.name))) names.set(key(row.name), index);
  });
  for (const addition of additions) {
    const name = key(addition.name);
    const index = name ? names.get(name) : undefined;
    if (index === undefined) {
      names.set(name, rows.length);
      rows.push(addition);
      continue;
    }
    const current = rows[index];
    rows[index] = {
      ...current,
      aliases: appendValues(current.aliases, addition.aliases),
      products: appendValues(current.products, addition.products),
      // Match the sorter's existing rule that any opt-out wins.
      wantFolder: current.wantFolder && addition.wantFolder,
      assets: mergeAssets(current.assets, addition.assets),
    };
  }
  return rows;
}

export function addReferences(existing: SponsorRow[], incoming: ReferenceAsset[], rowId?: string) {
  if (rowId) {
    const target = existing.find(row => row.id === rowId);
    if (!target) throw new Error('The selected vendor row is no longer available.');
    const assets = mergeAssets(target.assets, incoming);
    const added = assets.length - target.assets.length;
    const rows = added ? existing.map(row => row === target ? { ...row, assets, pendingLogoMatch: false } : row) : existing;
    return { rows, added, duplicates: incoming.length - added };
  }
  const seen = new Set(existing.flatMap(row => row.assets.map(assetKey)));
  const unique = uniqueAssets(incoming, seen);
  return {
    rows: unique.length ? matchLogos([...existing, ...rowsFromAssets(unique)], existing.length) : existing,
    added: unique.length,
    duplicates: incoming.length - unique.length,
  };
}

export interface ReferencePosition {
  rowId: string;
  index: number;
}

export interface ReferenceTarget {
  rowId: string;
  kind?: ReferenceKind;
}

export function assignVendor(rows: SponsorRow[], source: SponsorRow, targetId: string) {
  const target = rows.find(row => row.id === targetId);
  if (!target?.name.trim() || !isUnassigned(source)) return rows;
  return mergeRows(rows.filter(row => row !== source), [{ ...source, name: target.name }]);
}

export function removeReference(rows: SponsorRow[], from: ReferencePosition) {
  const source = rows.find(row => row.id === from.rowId);
  if (!source?.assets[from.index]) return rows;
  const assets = source.assets.filter((_, i) => i !== from.index);
  if (isBlankRow({ ...source, assets })) {
    return rows.filter(row => row !== source);
  }
  return rows.map(row => row === source ? { ...row, assets } : row);
}

// Move an asset to another vendor row or change its reference type without intra-row reordering.
export function moveReference(rows: SponsorRow[], from: ReferencePosition, to: ReferenceTarget) {
  const source = rows.find(row => row.id === from.rowId);
  const target = rows.find(row => row.id === to.rowId);
  const original = source?.assets[from.index];
  if (!source || !target || !original) return;
  const asset = to.kind && to.kind !== original.kind ? { ...original, kind: to.kind } : original;
  const sameRow = source === target;
  if (sameRow && asset === original) return;
  const remaining = sameRow ? rows : removeReference(rows, from);
  const assets = [...target.assets];
  if (sameRow) assets.splice(from.index, 1);
  const existing = assets.findIndex(item => assetKey(item) === assetKey(asset));
  let index = existing;
  if (existing < 0) {
    index = sameRow ? from.index : assets.length;
    assets.splice(index, 0, asset);
  }
  const next = remaining.map(row => row === target ? { ...row, assets, pendingLogoMatch: false } : row);
  const position = { rowId: target.id, index };
  return { rows: next, position, asset, target, kindChanged: asset.kind !== original.kind };
}
