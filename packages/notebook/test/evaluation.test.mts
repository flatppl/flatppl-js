import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { sourceNotes } from '../src/prose.ts';
import { bindInputs, compose, createNotebook, graphIdentity, liveText, liveValue, readNotebook, statistic, writeNotebook } from '../src/document.ts';

const engine = createRequire(import.meta.url)('../../engine/index.ts');

test('variants replace multiline and shared definitions without moving other bindings', () => {
  const doc = createNotebook();
  const source = 'x = (\n  1.0\n)\nz = x + y';
  doc.cells.shared = { kind: 'code', lines: ['y = x + 1.0'] };
  doc.cells.change = { kind: 'code', variant: 'alt', lines: ['x = 2.0', 'y = 3.0'] };
  doc.variants = { alt: { overrides: { x: 'change', y: 'change' } } };
  const baseline = compose(doc, source, 'baseline', engine);
  assert.equal(baseline.source, source + '\ny = x + 1.0');
  const alt = compose(doc, source, 'alt', engine);
  assert.equal(alt.issues.size, 0);
  assert.equal(alt.source.split('\n')[3], 'z = x + y');
  assert.equal(alt.owners.get(5), 'change');
  assert.equal(alt.owners.get(6), 'change');
  assert.deepEqual(engine.processSource(alt.source).diagnostics, []);
  assert.deepEqual(alt.source.split('\n').filter(line => line.trim()), ['z = x + y', 'x = 2.0', 'y = 3.0']);
});

test('overriding one statement preserves its neighbor on the same line', () => {
  const doc = createNotebook();
  doc.cells.change = { kind: 'code', variant: 'alt', lines: ['x = 2.0'] };
  doc.variants = { alt: { overrides: { x: 'change' } } };
  const alt = compose(doc, 'x = 1.0; z = x + 1.0', 'alt', engine);
  assert.match(alt.source, /z = x \+ 1\.0/);
  assert.deepEqual(engine.processSource(alt.source).diagnostics, []);
});

test('missing replacements and partial tuple overrides leave the original intact', () => {
  const doc = createNotebook();
  doc.variants = { alt: { overrides: { pr: 'change' } } };
  doc.cells.change = { kind: 'code', variant: 'alt', lines: ['other = 1.0'] };
  const missing = compose(doc, 'pr = 0.0', 'alt', engine);
  assert.match(missing.issues.get('change')!, /pr/);
  assert.ok(missing.source.startsWith('pr = 0.0'));
  doc.cells.change.lines = ['pr = Normal(mu = 0.0, sigma = 2.0)'];
  const source = 'm = jointchain(a = Normal(mu = 0.0, sigma = 1.0), b = Normal(mu = 0.0, sigma = 1.0))\n' +
    'fk, pr = disintegrate("b", m)';
  const partial = compose(doc, source, 'alt', engine);
  assert.match(partial.issues.get('change')!, /all outputs/);
  assert.ok(partial.source.startsWith(source));
});

test('live prose formats finite statistics and lists unresolved names once', () => {
  const series = { mean: 1.23456789, sd: Infinity, q: (p: number) => 10 * p };
  const runs = new Map([['sigma0.5/Pi_post', [{ title: 'draw.delta', series }]]]);
  assert.equal(liveValue('sigma0.5/Pi_post.draw.delta.mean', new Map(), name => runs.get(name)), series.mean);
  const result = liveText(['{{ mean }} {{median}} {{q05}}', '{{sd}} {{q100}} {{sd}}'], key => statistic(key, series));
  assert.deepEqual(result, {
    text: '1.23457 5 0.5\n[missing] [missing] [missing]',
    missing: ['sd', 'q100'],
  });
});

test('source notes stay on their opening line across shared and variant code cells', () => {
  const doc = createNotebook();
  doc.cells.extra = { kind: 'code', lines: ['# Keep these notes', 'y = x + 1.0', '###', 'One', '# Two', '###'] };
  doc.cells.alt = { kind: 'code', variant: 'alt', lines: ['% Hidden', 'z = y'] };
  const { source, owners } = compose(doc, '%%%md\n# Title\n%%%\nx = external(reals)', 'baseline', engine);
  const notes = sourceNotes(source);
  assert.deepEqual([...notes], [[0, '# Title'], [4, 'Keep these notes'], [6, 'One\n# Two']]);
  assert.equal(owners.get(4), 'extra');
});

test('input identity follows the resolved CSV column and retains exact decimal tokens', () => {
  const path = 'model.flatppl';
  const source = 'x = load_data("data.csv", cartpow(cartprod(x = reals), 1)).x';
  const resolutions = { [path]: { data: { 'data.csv': 'inputs/data.csv' } } };
  const api = {
    graph_hash(request: string) {
      assert.deepEqual(JSON.parse(request), { source, targets: ['x'], path, resolutions });
      return JSON.stringify({ version: 1, hash: 'model', ports: [[path, 'data.csv', ['x']]] });
    },
    // Expose the bytes passed to the digest, independent of the hash algorithm.
    input_digest: (bytes: Uint8Array) => new TextDecoder().decode(bytes),
  };
  function identity(csv: string) {
    const files = { 'inputs/data.csv': new TextEncoder().encode(csv) };
    return graphIdentity(api, engine, source, { path, bundle: { files, resolutions } }, ['x']);
  }
  const original = identity('x,y\n1.0000000000000001,2\n');
  assert.deepEqual(original, identity('y,x\n3,1.0000000000000001\n'));
  assert.notDeepEqual(original.inputs, identity('x,y\n1.0000000000000000,2\n').inputs);
  assert.throws(() => graphIdentity(api, engine, source, { path, bundle: { resolutions } }, ['x']), /Missing input data.csv/);
});
test('external input presets retain number tokens and source line positions', () => {
  const values = '{"readings":[-0,1.0000000000000000001]}';
  const preset = '{"format":"flatnb","version":1,"language":"flatppl","cells":{},"layout":[],' +
    '"inputPreset":"bench","inputPresets":{"bench":' + values + '}}';
  const doc = readNotebook(preset);
  const source = 'readings = external(\n  cartpow(reals,2)\n)\na = readings[1]';
  const bound = bindInputs(engine, source, doc.inputPresets!.bench);
  assert.deepEqual(bound.names, ['readings']);
  assert.equal(bound.source.split('\n')[3], 'a = readings[1]');
  assert.equal(new TextDecoder().decode(Object.values(bound.files)[0]), '[-0,1.0000000000000000001]');
  assert.ok(writeNotebook(doc).includes('1.0000000000000000001'));
  assert.equal(bindInputs(engine, source, {}).source, source);
});
