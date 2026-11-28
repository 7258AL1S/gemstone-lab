import assert from 'node:assert/strict';
import { test } from 'node:test';
import { formatProbability, validateFile } from '../src/display.ts';

const mb = 1024 ** 2;
const limits = ['JPEG', 'PNG', 'WEBP'];

test('prediction percentages keep tiny nonzero scores distinct from zero', () => {
  assert.equal(formatProbability(0.971234), '97.12%');
  assert.equal(formatProbability(0.00001234), '<0.01%');
  assert.equal(formatProbability(0.999999), '>99.99%');
  assert.equal(formatProbability(0), '0.00%');
});

test('file checks handle empty, unsupported, over-limit, and known supported extensions', () => {
  assert.equal(validateFile(new File(['ok'], 'stone.JPEG'), 8 * mb, limits), null);
  assert.match(validateFile(new File([], 'stone.png'), 8 * mb, limits), /空/);
  assert.match(validateFile(new File(['x'], 'stone.gif'), 8 * mb, limits), /JPG/);
  assert.match(validateFile(new File([new Uint8Array(8 * mb + 1)], 'stone.webp'), 8 * mb, limits), /8 MB/);
});
