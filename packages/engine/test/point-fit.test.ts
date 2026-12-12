'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { fitLayout, runFit } = require('../point-fit.ts');
const { createWorkerHandler } = require('../worker.ts');

const target = {
  dimension: 2, input: 'q', outputs: { value: 'value', gradient: 'grad', point: 'point' },
  domain: { set: 'record', fields: [{ name: 'x', set: { set: 'reals' } }, { name: 'y', set: { set: 'unitinterval' } }] },
  source: `q=elementof(cartpow(reals,2))
inputs=q
r=q[1]+q[2]-1.5
s=q[2]-0.5
outputs=(value=-(r^2+s^2)/2,grad=[-r,-r-s],point=(x=q[1],y=q[2]))`,
};

test('the fit worker supplies named starts, respects fixed values and solves for the remaining errors', async () => {
  const request = { id: 2, type: 'pointFit', target };
  const worker = createWorkerHandler();
  const { layout } = await worker.handle(request);
  assert.deepEqual(layout.map((p: any) => [p.name, p.start]), [['x', 0], ['y', 0.5]]);
  const { result } = await worker.handle({ ...request, options: {
    start: [0, 0.25], fixed: [false, true], uncertainty: 'hesse',
  } });
  assert.equal(result.mode.converged, true);
  assert.ok(Math.abs(result.mode.position[0] - 1.25) < 1e-6);
  assert.equal(result.mode.position[1], 0.25);
  assert.equal(result.measure.fields.y.samples[0], 0.25);
  assert.equal(result.measure.fields.x.samples[0], result.mode.position[0]);
  assert.ok(Math.abs(result.errors[0] - 1) < 1e-6);
  assert.ok(Number.isNaN(result.errors[1]));
  assert.equal(result.evaluations, result.mode.evaluations + 4);
});

test('an unattained supremum at zero is distinct from a closed bound', () => {
  const positive = { ...target, domain: { set: 'cartpow', shape: [2], of: { set: 'posreals' } } };
  const opts = { start: [1, 2], fixed: [false, true], uncertainty: 'hesse' };
  const open = runFit(positive, opts);
  assert.equal(open.mode.converged, false);
  assert.equal(open.measure, undefined);
  assert.match(open.mode.status, /open positive/);
  const closed = runFit({ ...target, domain: { set: 'cartpow', shape: [2], of: { set: 'nonnegreals' } } }, opts);
  assert.equal(closed.mode.converged, true);
  assert.equal(closed.mode.position[0], 0);
  assert.match(closed.warning, /bound/);
});

test('fit coordinates follow logical matrix order and the enclosing record', () => {
  const domain = { set: 'record', fields: [{ name: 'w', set: { set: 'cartpow', shape: [2, 2], of: { set: 'reals' } } }] };
  const layout = fitLayout({ ...target, dimension: 4, domain });
  assert.deepEqual(layout.map((p: any) => p.name), ['w[1,1]', 'w[1,2]', 'w[2,1]', 'w[2,2]']);
});

test('a single worker fit returns separate profile intervals at a custom confidence level', async () => {
  const worker = createWorkerHandler();
  const { result } = await worker.handle({ id: 3, type: 'pointFit', target, options: {
    start: [1, 0.5], uncertainty: 'profiles', indices: [1, 0], mass: 0.3829249225480262,
  } });
  // This level has a Normal cutoff of 0.5. Var(y) = 1, Var(x) = 2.
  const [y, x] = result.profiles;
  assert.ok(Math.abs(y.curve.lower) < 1e-6 && Math.abs(y.curve.upper - 1) < 1e-6);
  assert.ok(Math.abs(x.curve.lower - 1 + Math.SQRT1_2) < 1e-6);
  assert.ok(Math.abs(x.curve.upper - 1 - Math.SQRT1_2) < 1e-6);
});
