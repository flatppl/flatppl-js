import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { analyseDraft } from '../src/notebook/draft.ts';

const engine = createRequire(import.meta.url)('../../engine/index.ts');
function remaining(source: string) {
  const draft = analyseDraft(engine, source, {});
  assert.ok(draft.errors.size);
  assert.deepEqual(
    draft.analysis.diagnostics.filter((d: any) => d.severity === 'error'),
    []
  );
  return [...draft.analysis.bindings.keys()];
}

test('broken definitions cannot silently revert to a builtin or an earlier definition', () => {
  for (const rhs of ['', 'missing']) {
    assert.deepEqual(remaining('pi = ' + rhs + '\ny = pi + 1\nz = 9'), ['z']);
    assert.deepEqual(remaining('exp(x) = ' + rhs + '\ny = exp(3.0)\nz = 9'), ['z']);
  }
  assert.deepEqual(remaining('x = 2\nx =\nb = 19\nc = x + 3'), ['b']);
});

test('isolate incomplete arrays and stray characters without promoting keyword arguments', () => {
  for (const bad of ['@', 'x = [a,\n  bad+\n  ]', 'x = [\n1,2,']) {
    assert.deepEqual(remaining('a = 3\n' + bad + '\nb = a+1'), ['a', 'b']);
  }
  assert.deepEqual(remaining('x = Normal(\nmu = 1,\nsigma = 2\n)@\nd = sigma + 2'), []);
});

test('an error in an imported module only blocks the imports that reach it', () => {
  const d = analyseDraft(
    engine,
    [
      'a = load_module("broken.flatppl")',
      'b = load_module("valid.flatppl")',
      'x = a.v + 1',
      'y = b.v + 1',
    ].join('\n'),
    {
      path: 'main.flatppl',
      bundle: { sources: { 'broken.flatppl': 'v=2\nv=15', 'valid.flatppl': 'v=4' } },
    }
  );
  assert.deepEqual([...d.analysis.bindings.keys()], ['b', 'y']);
  assert.deepEqual([...d.errors.keys()], [0, 2]);
});
