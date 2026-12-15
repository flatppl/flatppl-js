import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire, stripTypeScriptTypes } from 'node:module';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const engine = require('../../engine/index.ts');

type Ref = { name: string; from: number; to: number };
interface Editor {
  bindingRefs(text: string): Ref[];
  builtinRefs(text: string): Ref[];
  bindingSpec(value: unknown, bindings: unknown): { targetId: string } | null;
}

function loadEditor(definitions = {}): Editor {
  const file = new URL('../src/editor.ts', import.meta.url);
  const scope: vm.Context = { FlatPPLEngine: engine, __FLATPPL_CONFIG__: { definitions } };
  vm.runInNewContext(stripTypeScriptTypes(readFileSync(file, 'utf8')), { globalThis: scope, window: scope },
    { filename: file.pathname });
  return scope.FlatPPLWebEditor;
}

/** Each binding-link range as `line:col name`, 1-based, for readable diffs. */
function refsOf(src: string) {
  const lines = src.split('\n');
  return Array.from(loadEditor().bindingRefs(src), ({ from, to, name }) => {
    let line = 0, start = 0;
    while (start + lines[line].length < from) { start += lines[line].length + 1; line++; }
    assert.equal(src.slice(from, to), name);
    return `${line + 1}:${from - start + 1} ${name}`;
  });
}

test('binding links cover binding targets and references only', () => {
  const src = [
    'x = 1',
    'a = 2',
    'f(x) = x^2 + a',
    'g = x -> x + a',
    'r = record(a = a, x = x)',
    'y = r.a',
    'k = f.(x)',
    'm ~ Normal(mu = a, sigma = 1)',
  ].join('\n');
  assert.deepEqual(refsOf(src), [
    '1:1 x', '2:1 a',
    // `x` is the parameter of f and of the lambda, not the binding x.
    '3:1 f', '3:14 a',
    '4:1 g', '4:14 a',
    // Keyword-argument names are not references.
    '5:1 r', '5:16 a', '5:23 x',
    // The member name `a` is local to r.
    '6:1 y', '6:5 r',
    '7:1 k', '7:5 f', '7:8 x',
    '8:1 m', '8:17 a',
  ]);
});

test('a binding name in a comment or a string gets no link', () => {
  assert.deepEqual(refsOf('x = 1\n# x here\ns = "x"'), ['1:1 x', '3:1 s']);
});

test('Spec hovers distinguish built-ins from binding links, fields, parameters and generated calls', () => {
  const editor = loadEditor({ Normal: {}, reals: {}, draw: {}, broadcast: {}, pow: {}, elementof: {} });
  const source = [
    'a = elementof(reals)',
    'y ~ Normal.(a, 1)',
    'x = a^2',
    'f(Normal) = Normal(0, 1)',
    'r = record(Normal = "Normal")',
    'field = r.Normal # Normal',
  ].join('\n');
  const refs = (text: string) => Array.from(editor.builtinRefs(text), ref => text.slice(ref.from, ref.to));
  assert.deepEqual(refs(source), ['elementof', 'reals', 'Normal']);
  const shadow = 'Normal(x) = x\nlocal = Normal(2)\nstandard = base.Normal(0, 1)';
  assert.deepEqual(refs(shadow), ['Normal']);
  assert.equal(editor.builtinRefs(shadow)[0].from, shadow.lastIndexOf('Normal'));
  assert.equal(editor.bindingRefs(shadow).filter(ref => ref.name === 'Normal').length, 2);
  assert.equal(loadEditor().builtinRefs(source).length, 0);
});

test('source hovers retain built-ins that analysis lowers to other calls', () => {
  const editor = loadEditor({ restrict: {}, ksuperpose: {} });
  const source = 'm = ksuperpose(Normal, weights, components)\np = restrict(m, obs)';
  const names = Array.from(editor.builtinRefs(source), ref => source.slice(ref.from, ref.to));
  assert.deepEqual(names, ['ksuperpose', 'restrict']);
});

test('graph help uses the visible call and scopes standard-module members by module', () => {
  const definitions = {
    Normal: { targetId: 'normal' }, draw: { targetId: 'draw' }, broadcast: { targetId: 'broadcast' },
    'polynomials.chebyshev': { targetId: 'chebyshev-poly' },
    'distances.chebyshev': { targetId: 'chebyshev-dist' },
  };
  const editor = loadEditor(definitions);
  const text = [
    'p = standard_module("polynomials", "0.1")',
    'd = standard_module("distances", "0.1")',
    'x ~ Normal.(0, 1)',
    'y = draw(Normal(0, 1))',
    'a = p.chebyshev(1, 0.1)',
    'b = d.chebyshev([1], [2])',
    'r = record(chebyshev = 1)',
    'c = r.chebyshev',
  ].join('\n');
  const { bindings } = engine.processSource(text);
  const target = (name: string) => editor.bindingSpec(bindings.get(name).node.value, bindings)?.targetId;
  assert.deepEqual(['x', 'y', 'a', 'b', 'c'].map(target), ['normal', 'draw', 'chebyshev-poly', 'chebyshev-dist', undefined]);
  assert.deepEqual(Array.from(editor.builtinRefs(text), ref => ref.name),
    ['Normal', 'draw', 'Normal', 'polynomials.chebyshev', 'distances.chebyshev']);
});
