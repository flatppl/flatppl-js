import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';

const require = createRequire(import.meta.url);
const { prepareSource, prepareInferenceTarget, orchestrator } = require('../../engine/index.ts');
const { compileInferenceTarget } = require('../../engine/gradient-inference.ts');
const glue = new URL('../dist/vendor/flatppl_wasm_api.js', import.meta.url);
const binary = new URL('../dist/vendor/flatppl_wasm_api_bg.wasm', import.meta.url);
const needsWasm = (!existsSync(glue) || !existsSync(binary)) && 'needs a web build with the WASM API';

test('the provisioned WASM expands a derivative into executable JS-engine source', {
  skip: needsWasm,
}, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = 'x = 3.0\nresult = gradient(x * x, rate = x).rate';
  const model = await prepareSource(source, {}, async () => api);
  assert.deepEqual(model.diagnostics.filter(diagnostic => diagnostic.severity === 'error'), []);
  const state = orchestrator.buildDerivations(model.linkedBindings);
  assert.equal(state.fixedValues.get('result'), 6); // d(x²)/dx = 2x at x = 3.
});

test('a gradient target retains an imported data file and differentiates the chart volume', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = 'm=load_module("sub/model.flatppl")\nselected=m.prior';
  const opts = { path: 'example/main.flatppl', bundle: {
    sources: { 'example/sub/model.flatppl': 'rate=load_data("rate.json",posreals)\nprior=Exponential(rate)' },
    files: { 'example/sub/rate.json': new TextEncoder().encode('2.5') },
  } };
  let preparations = 0;
  const t = compileInferenceTarget(await prepareInferenceTarget(source, 'selected', opts, async () => {
    preparations++; return api;
  }));
  for (const z of [-0.5, 0.4]) {
    const q = Float64Array.of(z), x = Math.exp(z), result = t.valueGrad(q);
    assert.ok(Math.abs(result.value - (Math.log(2.5) - 2.5 * x + z)) < 1e-12);
    assert.ok(Math.abs(result.grad[0] - (1 - 2.5 * x)) < 1e-12);
    assert.equal(t.constrain(q), x);
    assert.ok(Math.abs(t.unconstrain(x)[0] - z) < 1e-12);
  }
  assert.equal(preparations, 1);
  const bounded = await prepareInferenceTarget('hi=load_data("sub/rate.json",posreals)\nP=Uniform(interval(0.0,hi))',
    'P', opts, async () => api);
  assert.deepEqual(bounded.domain, { set: 'interval', lo: 0, hi: 2.5 });
  assert.equal(compileInferenceTarget(bounded).constrain(Float64Array.of(0)), 1.25);
  const inline = await prepareInferenceTarget('P=Uniform(interval(0.0,2.0*load_data("sub/rate.json",posreals)))',
    'P', opts, async () => api);
  assert.equal(compileInferenceTarget(inline).constrain(Float64Array.of(0)), 2.5);
});

test('a joint target uses indexed data bounds and a table-derived Normal mean', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = `settings=load_data("settings.json",cartprod(limits=cartpow(reals,2)))
rows=load_data("rows.csv",cartpow(cartprod(v=reals),2))
P=joint(x=Uniform(interval(settings.limits[1],settings.limits[2])),z=Normal(sum(rows.v),1.0))`;
  const opts = { path: 'main.flatppl', bundle: { sources: {
    'settings.json': '{"limits":[1,4]}', 'rows.csv': 'v\n2\n3\n',
  } } };
  const t = compileInferenceTarget(await prepareInferenceTarget(source, 'P', opts, async () => api));
  const q = new Float64Array(2);
  assert.equal(t.constrain(q).x, (1 + 4) / 2);
  assert.equal(t.valueGrad(q).grad[1], 2 + 3);
});

test('constrained vector targets round-trip through their charts', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  for (const [source, dimension, invalid = [2, 4, 0]] of [
    ['P=Dirichlet([2.0,3.0,4.0])', 2],
    ['P=tilt(iid(Normal(0.0,1.0),3),Lebesgue(zerosum(3)))', 2],
    ['P=tilt(iid(Normal(0.0,1.0),3),Lebesgue(ordered(3)))', 3],
    ['P=Lebesgue(cartpow(stdsimplex(3),2))', 4, [[0.2, 0.3, 0.4], [0.2, 0.3, 0.5]]],
  ]) {
    const target = compileInferenceTarget(await prepareInferenceTarget(source, 'P', {}, async () => api));
    assert.equal(target.dimension, dimension);
    const q = new Float64Array(dimension).fill(0.3);
    assert.ok(target.unconstrain(target.constrain(q)).every((x, i) => Math.abs(x - q[i]) < 1e-12));
    assert.throws(() => target.unconstrain(invalid), /requires a value in/);
    const grad = target.valueGrad(q).grad;
    for (let i = 0; i < dimension; i++) {
      const step = q.slice();
      step[i] += 1e-5; const plus = target.valueGrad(step).value;
      step[i] -= 2e-5; const minus = target.valueGrad(step).value;
      assert.ok(Math.abs(grad[i] - (plus - minus) / 2e-5) < 1e-7);
    }
  }
});
