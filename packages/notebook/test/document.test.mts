import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createNotebook, linkedSource, modelText, readNotebook, writeNotebook } from '../src/document.ts';

test('a document keeps exact source text independent of the order of its views', () => {
  const notebook = createNotebook();
  notebook.source = null;
  const source = '# μ\nx = 1.0000000000000001\n\ny = x + 1.0\n';
  notebook.cells = {
    model: { kind: 'code', lines: source.split('\n') },
    c1: { kind: 'binding', binding: 'x' }, c2: { kind: 'binding', binding: 'y' },
  };
  notebook.layout = ['c2', 'c1'];
  const saved = writeNotebook(notebook);
  const reopened = readNotebook(saved);
  assert.equal(writeNotebook(reopened), saved);
  assert.equal(modelText(reopened), source);
  assert.equal(linkedSource(reopened, 'test.flatnb'), null);
  reopened.layout.reverse();
  assert.equal(modelText(reopened), source);
});

test('a sidecar uses a sibling model or names it explicitly', () => {
  const doc = createNotebook();
  assert.equal(linkedSource(doc, 'test.flatnb'), 'test.flatppl');
  doc.source = 'models/regression.flatppl';
  doc.cells.contrast = { kind: 'code', lines: ['delta = a[1] - a[3]'] };
  assert.equal(linkedSource(doc, 'test.flatnb'), doc.source);
  assert.throws(() => modelText(doc), /linked/);
  assert.equal(modelText(doc, 'a = [1,2,3]'), 'a = [1,2,3]\ndelta = a[1] - a[3]');
});

test('broken references and unknown document formats fail before opening a model', () => {
  const doc = createNotebook();
  for (const fields of [{ version: 2 }, { language: 'R' }, { layout: ['missing'] },
    { layout: ['constructor'] }, { source: '/private/model.flatppl' }, { runs: { a: {} } }]) {
    assert.throws(() => readNotebook(JSON.stringify({ ...doc, ...fields })));
  }
});
