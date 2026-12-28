import test from 'node:test';
import assert from 'node:assert/strict';
import { nextLoupePhoto } from '../src/reviewSequence.ts';

const photos = (...ids) => ids.map(id => ({ id }));

test('removing a burst representative follows its sibling even when the tiles reorder', () => {
  const current = photos('B', 'A2');
  assert.equal(nextLoupePhoto(photos('A1', 'A2', 'B'), 'A1', current), current[1]);
});

test('removing a whole burst from its third frame advances to the next surviving tile', () => {
  const previous = photos('A1', 'A2', 'A3', 'B', 'C', 'D');
  const current = photos('B', 'C', 'D');
  assert.equal(nextLoupePhoto(previous, 'A3', current), current[0]);
});

test('removing the last burst falls back to the previous frame or an empty queue', () => {
  const previous = photos('A', 'B1', 'B2');
  assert.equal(nextLoupePhoto(previous, 'B2', photos('A')).id, 'A');
  assert.equal(nextLoupePhoto(previous, 'B2', []), undefined);
});
