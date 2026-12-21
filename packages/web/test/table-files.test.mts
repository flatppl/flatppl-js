import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from '../src/tables/files.ts';

const decode = (bytes: Uint8Array) => new TextDecoder().decode(bytes);
test('delimited tables retain quoted nulls, separators and line endings', async () => {
  for (const [ext, sep] of [
    ['csv', ','],
    ['csv', ';'],
    ['tsv', '\t'],
    ['wsv', ' '],
  ]) {
    const original =
      ['x', 'label'].join(sep) +
      '\r\n' +
      ['2', '"NA"'].join(sep) +
      '\r\n' +
      ['3', '"two words"'].join(sep) +
      '\r\n';
    const f = await readFile('a.' + ext, Buffer.from(original));
    f.columns[0].cells[0].raw = '4';
    assert.equal(decode(f.write(f.columns)), original.replace('2', '4'));
  }
});

test('JSON tables round-trip records, matrices, columns and lines', async () => {
  for (const input of [
    [
      { x: 1, y: null },
      { x: 2, y: 'a' },
    ],
    [
      [1, null],
      [2, 'a'],
    ],
    { x: [1, 2], y: [null, 'a'] },
  ]) {
    const f = await readFile('a.json', Buffer.from(JSON.stringify(input)));
    assert.deepEqual(JSON.parse(decode(f.write(f.columns))), input);
  }
  const lines = '{"x":1,"y":"a"}\n{"x":2,"y":null}\n';
  const f = await readFile('a.jsonl', Buffer.from(lines));
  f.columns[0].cells[0].raw = '7';
  assert.equal(decode(f.write(f.columns)), lines.replace('1', '7'));
  await assert.rejects(readFile('a.json', Buffer.from('[[1,2],[3]]')), /rectangular/);
});
