import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { bindInputs } from '../src/document.ts';

const engine = createRequire(import.meta.url)('../../engine/index.ts');

test('only the external builtin binds an input, even with local functions and grouped calls', () => {
  const source = 'x = external(reals)\ny = base.external(reals)\nexternal = value -> 99.0';
  const bound = bindInputs(engine, source, { x: 1, y: 2 });
  assert.deepEqual(bound.names, ['y']);
  assert.equal(bound.source, source.replace('base.external(', 'base.load_data("notebook-input-0.json", '));

  const grouped = 'load_data = (path, valueset) -> 99.0\nx = (\n external\n)(reals)';
  const result = bindInputs(engine, grouped, { x: 2 });
  assert.equal(result.source, grouped.replace('external\n)(', 'base.load_data\n)("notebook-input-0.json", '));
});

test('supplying a reading preserves the calibration data loaded by an imported module', async () => {
  const path = 'main.flatppl';
  const code = 'm = load_module("constants.flatppl")\nreading = external(reals)\nresult = m.gain * reading';
  const data: Record<string, Uint8Array> = {
    'constants.flatppl': Buffer.from('gain = load_data("notebook-input-0.json", reals)'),
    'notebook-input-0.json': Buffer.from('99'),
  };
  const original = await engine.resolveBundleBytes(path, Buffer.from(code), (id: string) => data[id]);
  const { source, files } = bindInputs(engine, code, { reading: 2 }, original.files);
  const bundle = await engine.resolveBundleBytes(path, Buffer.from(source), (id: string) => files[id] ?? data[id]);
  const compiled = engine.processSource(source, { path, bundle });
  assert.deepEqual(compiled.diagnostics, []);
  const state = engine.orchestrator.buildDerivations(compiled.linkedBindings, {
    moduleRegistry: compiled.linkedModuleRegistry,
  });
  assert.equal(state.fixedValues.get('result'), 198);
});
