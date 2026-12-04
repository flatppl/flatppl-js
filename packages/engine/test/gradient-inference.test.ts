'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { compileInferenceTarget, sampleGradientChains, summarizeGradientChains } = require('../gradient-inference.ts');
const { prepareInferenceTarget } = require('../index.ts');

const target = {
  dimension: 2, input: 'q', outputs: { value: 'value', gradient: 'grad', point: 'point' },
  domain: { set: 'record', fields: [{ name: 'shift', set: { set: 'reals' } }, { name: 'scale', set: { set: 'posreals' } }] },
  source: `q = elementof(cartpow(reals, 2))
inputs = q
shift = q[1]
scale = exp(q[2])
energy = (shift^2 + scale^2) / 2.0
lp = q[2] - energy
g = [-shift, 1.0 - scale^2]
point = (shift=shift, scale=scale)
outputs = (value=lp, grad=g, point=point)`,
  inverse: { input: 'point', source: `point = elementof(cartprod(shift=reals, scale=posreals))
inputs = point
outputs = [point.shift, log(point.scale)]` },
};

test('preparation supplies the typed data at each original inline call', async () => {
  const source = '% 📐\nflags=load_data("flags.json",cartpow(booleans,2))\nP=Uniform(interval(0.0,2.0*load_data("hi.json",posreals)))';
  const opts = { path: 'example/model.flatppl', bundle: { sources: {
    'example/flags.json': '[true,false]', 'example/hi.json': '4.0',
  } } };
  await prepareInferenceTarget(source, 'P', opts, async () => ({
    prepare_inference_target(text: string) {
      const { fixedCalls } = JSON.parse(text);
      assert.deepEqual(fixedCalls[opts.path], { [source.indexOf('load_data')]: [true, false],
        [source.lastIndexOf('load_data')]: 4 });
      return JSON.stringify({ sources: {} });
    },
  }));
});

test('one dynamic score and gradient share the model chart', () => {
  const compiled = compileInferenceTarget(target);
  for (const q of [Float64Array.of(0.7, -0.5), Float64Array.of(-1.3, 0.6)]) {
    const r = compiled.valueGrad(q);
    const s = Math.exp(q[1]);
    assert.ok(Math.abs(r.value - (q[1] - (q[0] ** 2 + s * s) / 2)) < 1e-14);
    assert.deepEqual(r.grad, Float64Array.of(-q[0], 1 - s * s));
    const p = compiled.constrain(q);
    assert.deepEqual(p, { shift: q[0], scale: s });
    const z = compiled.unconstrain(p);
    assert.ok(Math.abs(z[1] - q[1]) < 1e-15);
    assert.equal(z[0], q[0]);
  }
});

test('the score and gradient reuse a scan across bindings at each new point', (t: import('node:test').TestContext) => {
  const compiled = compileInferenceTarget({ ...target, dimension: 1, source: `
q = elementof(cartpow(reals, 1))
inputs = q
step(s, x) = s + x
lp = sum(scan(step, q[1], [1.0, 2.0]).^2) / 2.0
g = [sum(scan(step, q[1], [1.0, 2.0]))]
outputs = (value=lp, grad=g, point=q)` });
  const scan = t.mock.method(require('../ops.ts').lookup('scan'), 'logical');
  for (const x of [3, 5]) {
    const r = compiled.valueGrad(Float64Array.of(x));
    assert.equal(r.value, ((x + 1) ** 2 + (x + 3) ** 2) / 2);
    assert.deepEqual(r.grad, Float64Array.of(2 * x + 4));
  }
  assert.equal(scan.mock.callCount(), 2);
});

test('seeded logical chains have the same draws and diagnostics under different worker partitions', async () => {
  const opts = { backend: 'nuts', draws: 30, warmup: 60, initPositions: Array(4).fill({ shift: 0.0, scale: 1.0 }) };
  const serial = await sampleGradientChains(target, [0, 1, 2, 3], 12, opts);
  const separate = await Promise.all([3, 1, 0, 2].map(id => sampleGradientChains(target, [id], 12, opts)));
  const combined = summarizeGradientChains('nuts', separate.flat());
  assert.deepEqual(combined, summarizeGradientChains('nuts', serial));
  assert.equal(combined.diagnostics.nSamples, 120);
  assert.equal(combined.fields.scale.samples.length, 120);
  assert.ok(combined.fields.scale.samples.every((x: number) => x > 0));
  assert.ok(Number.isFinite(combined.diagnostics.perParam.scale.rHat));
  assert.equal(combined.diagnostics.samplingStats[0].length, 30);
});
