// Run with node --experimental-strip-types --test tests/vendorReferences.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { referenceBatches } from '../src/referenceFiles.ts';
import {
  addReferences, assignVendor, extractJsonPayload, isBlankRow, isReferenceKind, matchLogos,
  mergeRows, mergeTagValues, moveReference, newSponsor, removeReference, rowsFromAssets,
} from '../src/vendorRows.ts';

const asset = (name, sha256, kind = 'logo') => ({ name, sha256, source_sha256: sha256, kind });
const position = (row, index) => ({ rowId: row.id, index });
const picked = path => ({ size: 10, name: path.split('/').at(-1), webkitRelativePath: path });

test('all folder names are ignored, including nested tiers, identical filenames and vendor names', async () => {
  const files = [
    picked('Refs/In-kind/Logo.png'), picked('Refs/Sponsors/Indomie/Logo.png'), picked('Refs/Acme/Logo.png'),
    picked('Refs/Defang.svg'), picked('Refs/.cache/photo.jpg'), picked('Refs/file.txt'),
  ];
  const { batches, skipped } = await referenceBatches(files);
  assert.equal(skipped, 1);
  assert.deepEqual(batches, [files.slice(0, 4)]);
});

test('a dropped directory is read until the last page without truncating the selection', async () => {
  const files = Array.from({ length: 157 }, (_, i) => picked('Refs/Indomie/' + i + '.heic'));
  const entries = files.map(file => ({
    name: file.name, fullPath: '/' + file.webkitRelativePath, isFile: true, file: resolve => resolve(file),
  }));
  const directory = {
    isDirectory: true, name: 'Refs',
    createReader: () => ({ readEntries: resolve => resolve(entries.splice(0, 100)) }),
  };
  const { batches } = await referenceBatches({ items: [{ webkitGetAsEntry: () => directory }] });
  assert.deepEqual(batches.map(batch => batch.length), [32, 32, 32, 32, 29]);
  assert.deepEqual(batches.flat(), files);
});

test('dropping a folder alongside a loose file keeps each image separate', async () => {
  const entry = path => ({
    isFile: true, name: path.split('/').at(-1), fullPath: '/' + path, file: resolve => resolve(picked(path)),
  });
  const files = [entry('Indomie/logo.png'), entry('Indomie/variants/white.png')];
  const folder = {
    isDirectory: true, name: 'Indomie',
    createReader: () => ({ readEntries: resolve => resolve(files.splice(0)) }),
  };
  const items = [folder, entry('IMG_1234.jpg')].map(item => ({ webkitGetAsEntry: () => item }));
  const { batches } = await referenceBatches({ items });
  assert.deepEqual(batches.flat().map(file => file.name), ['logo.png', 'white.png', 'IMG_1234.jpg']);
});

test('large images are batched by bytes without truncating a folder', async () => {
  const files = [100, 100, 100, 300, 1].map((size, i) => ({ ...picked(i + '.png'), size: size * 1024 * 1024 }));
  const { batches } = await referenceBatches(files);
  assert.deepEqual(batches.map(batch => batch.length), [2, 1, 1, 1]);
  assert.deepEqual(batches.flat(), files);
});

test('timestamped notes and fenced prose still use local extraction', () => {
  assert.equal(extractJsonPayload('[09:30] Acme will sponsor lunch'), null);
  assert.equal(extractJsonPayload('```text\nAcme will sponsor lunch\n```'), null);
  const json = '{"sponsors":["Acme"]}';
  assert.equal(extractJsonPayload(json), json);
  assert.equal(extractJsonPayload('Here is the draft\n```json\n' + json + '\n```'), json);
});

test('a ten-logo batch starts ten independent unnamed rows, even if filenames match vendors', () => {
  const logos = Array.from({ length: 10 }, (_, i) => asset('Indomie', String(i)));
  const rows = matchLogos([newSponsor('Indomie'), ...rowsFromAssets(logos)]);
  assert.equal(rows.length, 11);
  assert.equal(new Set(rows.map(row => row.id)).size, 11);
  assert.deepEqual(rows[0].assets, []);
  assert.deepEqual(rows.slice(1).map(row => [row.name, row.assets]), logos.map(logo => ['', [logo]]));
});

test('only unique exact logo text matches an existing name or alias in either import order', () => {
  const vendor = { ...newSponsor('Indomie'), aliases: ['Indo', 'ID'], products: ['Cup noodles'] };
  const logos = ['Indomie', ' indo ', 'INDOMIE'].map((text, i) => ({
    ...asset('IMG', String(i % 2)), logo_text: text,
  }));
  const expected = [{ ...vendor, assets: logos.slice(0, 2) }];
  assert.deepEqual(matchLogos([vendor, ...rowsFromAssets(logos)]), expected);
  assert.deepEqual(matchLogos(mergeRows(rowsFromAssets(logos), [vendor])), expected);
  const keep = [
    vendor, { ...newSponsor('Other'), aliases: ['Indo'] },
    ...rowsFromAssets([logos[1], { ...logos[0], logo_text: 'Indomie snacks' }, { ...logos[0], kind: 'booth' }]),
    { ...rowsFromAssets([logos[0]])[0], aliases: ['My edit'] },
    { ...newSponsor(), assets: logos.slice(0, 2) },
  ];
  assert.deepEqual(matchLogos(keep), keep);
});

test('assigning an unnamed row combines all its images and preserves vendor details', () => {
  const named = { ...newSponsor('Indomie'), products: ['Noodles'], assets: [asset('Acme', 'a')] };
  const loose = { ...newSponsor(), aliases: ['Indo'], assets: [asset('Logo', 'a'), asset('Second', 'b')] };
  const rows = assignVendor([named, loose], loose, named.id);
  assert.equal(rows.length, 1);
  assert.deepEqual(rows[0], { ...named, aliases: ['Indo'], assets: [named.assets[0], loose.assets[1]] });
});

test('explicit vendors survive alias collisions in either order and ambiguous OCR stays unassigned', () => {
  const a = newSponsor('Acme');
  const b = { ...newSponsor('Beta'), aliases: ['Acme'] };
  const logo = { ...asset('IMG', 'x'), logo_text: 'Acme' };
  for (const vendors of [[a, b], [b, a]]) {
    const rows = mergeRows([], vendors);
    assert.deepEqual(rows, vendors);
    assert.equal(addReferences(rows, [logo]).rows[2].name, '');
  }
});

test('imported labels with commas remain whole when merging and matching', () => {
  const vendor = newSponsor('Corp');
  const labels = { ...newSponsor('Corp'), aliases: ['Acme, Inc.'], products: ['Cup, blue'] };
  const rows = mergeRows([vendor], [labels]);
  assert.deepEqual(rows[0].aliases, labels.aliases);
  assert.deepEqual(rows[0].products, labels.products);
  const logos = ['Acme, Inc.', 'Inc.'].map(text => ({ ...asset('IMG', text), logo_text: text }));
  assert.deepEqual(addReferences(rows, logos).rows.map(row => row.assets), [[logos[0]], [logos[1]]]);
});

test('a manual logo move survives new uploads, failed uploads, duplicates and later list imports', () => {
  const logo = { ...asset('IMG', 'x'), logo_text: 'Acme' };
  const vendor = { ...newSponsor('Acme'), assets: [logo] };
  const loose = newSponsor();
  const { rows } = moveReference([vendor, loose], position(vendor, 0), { rowId: loose.id });
  for (const incoming of [[], [logo], [asset('Other', 'y')]]) {
    const result = addReferences(rows, incoming);
    assert.deepEqual(matchLogos(mergeRows(result.rows, [newSponsor('Other')]))[1].assets, [logo]);
  }
});

test('per-row counts and bulk deduplication use original hashes even for identical previews', () => {
  const a = asset('IMG', 'normalized');
  const b = { ...a, source_sha256: 'different-original' };
  const row = { ...newSponsor('Corp'), assets: [a] };
  const result = addReferences([row], [a, b, b], row.id);
  assert.equal(result.added, 1);
  assert.equal(result.duplicates, 2);
  assert.deepEqual(result.rows[0].assets, [a, b]);
  assert.equal(addReferences(result.rows, [b], row.id).added, 0);
  assert.equal(addReferences([row], [a, b, b]).added, 1);
});

test('uploads from older servers stay distinct by stored asset path', () => {
  const logo = { kind: 'logo', sha256: 'normalized', name: 'Acme' };
  const files = ['a', 'b', 'b'].map(file => ({ ...logo, file }));
  const result = addReferences([newSponsor('Acme')], files);
  assert.equal(result.added, 2);
  assert.deepEqual(result.rows.map(row => row.name), ['Acme', '', '']);
});

test('moving or removing the last loose image clears its placeholder without losing user edits', () => {
  const [loose] = rowsFromAssets([asset('IMG', 'a')]);
  const named = newSponsor('Indomie');
  const moved = moveReference([loose, named], position(loose, 0), position(named, 0));
  assert.deepEqual(moved.rows, [{ ...named, assets: loose.assets }]);
  assert.deepEqual(removeReference([loose, named], position(loose, 0)), [named]);
  for (const change of [{ name: 'Other' }, { products: ['Snack'] }, { aliases: ['ABC'] }, { wantFolder: false }]) {
    const edited = { ...loose, ...change };
    assert.deepEqual(removeReference([edited], position(edited, 0)), [{ ...edited, assets: [] }]);
  }
});

test('manual duplicates share references and opt-outs while distinct names and blank rows stay editable', () => {
  const a = { ...newSponsor('Indomie'), aliases: ['Indo'], products: ['Noodles'], assets: [asset('Indomie', 'a')] };
  const b = { ...newSponsor(' indomie '), aliases: ['INDO', 'Mi'], products: ['Cup'], wantFolder: false,
    assets: [asset('Indomie', 'a'), asset('Indomie', 'b')] };
  const other = [newSponsor('Indomie Snacks'), newSponsor('Indo'), newSponsor(), newSponsor()];
  const merged = mergeRows([], [a, b, ...other]);
  assert.deepEqual(merged, [{ ...a, aliases: ['Indo', 'Mi'], products: ['Noodles', 'Cup'], wantFolder: false, assets: b.assets }, ...other]);
});

test('same-row same-kind moves are ignored and cross-row moves preserve kind and deduplicate', () => {
  const assets = [asset('Acme', 'a'), asset('Acme', 'b'), asset('Acme', 'c')];
  const a = { ...newSponsor('Acme'), assets };
  const b = { ...newSponsor('Indomie'), assets: [assets[0]] };
  assert.equal(moveReference([a, b], position(a, 0), { rowId: a.id }), undefined);
  assert.equal(moveReference([a, b], position(a, 0), { rowId: a.id, kind: 'logo' }), undefined);
  const duplicate = moveReference([a, b], position(a, 0), { rowId: b.id });
  assert.deepEqual(duplicate.rows[1].assets, [assets[0]]);
  assert.deepEqual(duplicate.position, position(b, 0));
  const transfer = moveReference([a, b], position(a, 2), { rowId: b.id });
  assert.deepEqual(transfer.rows[0].assets, assets.slice(0, 2));
  assert.deepEqual(transfer.rows[1].assets, [assets[0], assets[2]]);
  assert.deepEqual(transfer.position, position(b, 1));
  assert.equal(transfer.kindChanged, false);
});

test('dropping on a typed section changes the kind, while a vendor row preserves it', () => {
  const logo = asset('IMG', 'one');
  const product = { ...logo, kind: 'product' };
  const a = { ...newSponsor('A'), assets: [logo] };
  const b = { ...newSponsor('B'), assets: [logo] };
  const change = moveReference([a, b], position(a, 0), { rowId: a.id, kind: 'product' });
  assert.deepEqual(change.rows[0].assets, [product]);
  assert.equal(change.kindChanged, true);
  const transfer = moveReference(change.rows, change.position, { rowId: b.id });
  assert.deepEqual(transfer.rows[1].assets, [logo, product]);
  assert.equal(transfer.kindChanged, false);
  const duplicate = moveReference(transfer.rows, transfer.position, { rowId: b.id, kind: 'logo' });
  assert.deepEqual(duplicate.rows[1].assets, [logo]);
  assert.deepEqual(duplicate.position, position(b, 0));
  assert.equal(duplicate.kindChanged, true);
});

test('bulk unassigned drops skip duplicate assets already present or repeated in one batch', () => {
  const existingLogo = asset('Indomie', 'dup');
  const newLogo = asset('Acme', 'fresh');
  const existing = [{ ...newSponsor('Indomie'), assets: [existingLogo] }];
  const result = addReferences(existing, [existingLogo, newLogo, { ...newLogo, name: 'Copy' }]);
  assert.equal(result.added, 1);
  assert.equal(result.duplicates, 2);
  assert.equal(result.rows.length, 2);
  assert.deepEqual(result.rows[0], existing[0]);
  assert.deepEqual(result.rows[1].name, '');
  assert.deepEqual(result.rows[1].assets, [newLogo]);
});

test('mergeTagValues splits pasted delimiters, trims, skips blanks and deduplicates case-insensitively', () => {
  assert.deepEqual(
    mergeTagValues(['MLH', 'EA'], ' mlh, TD;\n\nSFU Surge , ea , ; RBC '),
    ['MLH', 'EA', 'TD', 'SFU Surge', 'RBC'],
  );
  assert.deepEqual(mergeTagValues([], ' , ; \n '), []);
});

test('isBlankRow and isReferenceKind classify rows and kinds cleanly', () => {
  assert.equal(isBlankRow(newSponsor()), true);
  assert.equal(isBlankRow({ ...newSponsor('Acme') }), false);
  assert.equal(isBlankRow({ ...newSponsor(), wantFolder: false }), false);
  assert.equal(isBlankRow({ ...newSponsor(), assets: [asset('IMG', 'a')] }), false);
  for (const kind of ['logo', 'product', 'booth', 'headshot']) {
    assert.equal(isReferenceKind(kind), true);
  }
  assert.equal(isReferenceKind('other'), false);
  assert.equal(isReferenceKind(undefined), false);
});
