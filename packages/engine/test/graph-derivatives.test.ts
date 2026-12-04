'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');
const { prepareSource, orchestrator } = require('../index.ts');

test('ordinary calls and unused source files keep synchronous preparation', () => {
  const source = 'gradient(x) = x + 1.0\nresult = gradient(2.0)';
  const options = { bundle: { sources: { 'unused.flatppl': 'g = gradient(a, a)' } } };
  const model = prepareSource(source, options, () => assert.fail('unexpected WASM load'));
  assert.equal(model.execution.source, source);
  assert.equal(model.execution.opts, options);
  assert.equal(orchestrator.buildDerivations(model.linkedBindings).fixedValues.get('result'), 3);
});

test('an imported derivative expands once and keeps the original module for editing', async () => {
  const modelSource = 'x = 3.0\nslope = base.gradient(x * x, rate = x).rate';
  const source = 'm = load_module("model.flatppl")\nresult = m.slope';
  const opts = { path: 'q.flatppl', bundle: { sources: { 'model.flatppl': modelSource } } };
  let calls = 0;
  const model = await prepareSource(source, opts, async () => ({
    expand_derivatives(input: string) {
      calls++;
      const request = JSON.parse(input);
      assert.equal(request.source, source);
      assert.equal(request.sources['model.flatppl'], modelSource);
      return JSON.stringify({ source, sources: { 'model.flatppl': 'x = 3.0\nslope = x + x' } });
    },
  }));
  assert.equal(calls, 1);
  assert.equal(model.bundle.sources['model.flatppl'], modelSource);
  assert.equal(model.modules.get('model.flatppl').bindings.get('slope').node.value.type, 'FieldAccess');
  assert.deepEqual(model.modules.get('model.flatppl').diagnostics.filter((d: any) => d.severity === 'error'), []);
  assert.equal(model.execution.opts.bundle.sources['model.flatppl'], 'x = 3.0\nslope = x + x');
  assert.deepEqual(model.diagnostics.filter((d: any) => d.severity === 'error'), []);
  assert.equal(orchestrator.buildDerivations(model.linkedBindings).fixedValues.get('result'), 6);
});

test('a failed source expansion reports the derivative in its original module', async () => {
  const source = 'm = load_module("model.flatppl")\nresult = m.slope';
  const moduleSource = 'x = 2.0\nfirst = gradient(x, x)\nslope = gradient(x, x)';
  const opts = { path: 'q.flatppl', bundle: { sources: { 'model.flatppl': moduleSource } } };
  const start = moduleSource.lastIndexOf('gradient');
  const model = await prepareSource(source, opts, async () => ({
    expand_derivatives() {
      return JSON.stringify({ error: { path: 'model.flatppl', message: 'test expansion failure',
        loc: { start, end: moduleSource.length } } });
    },
  }));
  const failure = model.diagnostics.find((d: any) => d.message === 'test expansion failure');
  assert.equal(failure.path, 'model.flatppl');
  assert.deepEqual(failure.loc.start, { line: 2, col: 8 });
});

test('a fixed derivative of an imported draw clears the provisional stochastic export error', async () => {
  const source = 'm = load_module("normal.flatppl")\nresult = m.dm';
  const lib = 'mu = 1.25\nsigma = 2.5\ny ~ Normal(mu, sigma)\ng = gradient(y, mu)\ndm = g.mu';
  const opts = { bundle: { sources: { 'normal.flatppl': lib } } };
  const model = await prepareSource(source, opts, async () => ({
    expand_derivatives() {
      return JSON.stringify({ source, sources: { 'normal.flatppl': lib.replace('gradient(y, mu)', '(mu = 1.0)') } });
    },
  }));
  assert.deepEqual(model.diagnostics.filter((d: any) => d.severity === 'error'), []);
  assert.deepEqual(model.bindings.get('result').diagnostics || [], []);
  assert.equal(orchestrator.buildDerivations(model.linkedBindings).fixedValues.get('result'), 1);
});
