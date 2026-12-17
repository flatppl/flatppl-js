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

test('a grid can include the exact maximum even when Minuit stops just short of it', () => {
  const fit = runFit(target, { uncertainty: 'grid', indices: [0, 1],
    gridAxes: [[0, 1, 2], [0, 0.5, 1]], minuit: { method: 'migrad' } });
  assert.equal(fit.warning, undefined);
  assert.deepEqual(fit.grid.best, [1, 0.5]);
  assert.deepEqual(Array.from(fit.grid.deviance), [2.5, 0.5, 0.5, 1, 0, 1, 0.5, 0.5, 2.5]);
});

test('independent grid refits use the supplied nuisance start at every point', () => {
  const { profileGrid } = require('../fit-marginal.ts');
  const problem = {
    initial: Float64Array.of(0, 0, 7), lower: new Float64Array(3).fill(-10), upper: new Float64Array(3).fill(10),
  };
  const mode = { position: Float64Array.of(0, 0, 1), value: 0, converged: true };
  const starts: number[][] = [];
  function refit({ initial }: { initial: Float64Array }) {
    starts.push(Array.from(initial));
    const [x, y] = initial;
    return { position: Float64Array.of(x, y, x + y), value: -x * x - y * y, converged: true };
  }
  profileGrid(problem, mode, [0, 1], [[1, 2], [3, 4]], refit, true);
  assert.deepEqual(starts, [[1, 3, 7], [1, 4, 7], [2, 3, 7], [2, 4, 7]]);
});

test('a stalled grid retry keeps both axes fixed when it uses the joint nuisance optimum', () => {
  const { profileGrid } = require('../fit-marginal.ts');
  // With no iterations available, only the joint nuisance start can converge.
  const problem = {
    initial: Float64Array.of(0, 0, 7), lower: new Float64Array(3).fill(-10), upper: new Float64Array(3).fill(10),
    maxIterations: 0,
    valueGrad([x, y, z]: Float64Array) {
      return { value: -(x * x + y * y + z * z) / 2, grad: [-x, -y, -z] };
    },
  };
  const mode = { position: new Float64Array(3), value: 0, converged: true };
  const grid = profileGrid(problem, mode, [0, 1], [[1, 2], [3, 4]], undefined, true);
  assert.deepEqual(Array.from(grid.deviance), [0, 3, 7, 10]);
});

test('a rectangular scan profiles the remaining parameter and subtracts the best grid score', () => {
  const model = {
    dimension: 3, input: 'q', outputs: target.outputs, domain: { set: 'cartpow', shape: [3], of: { set: 'reals' } },
    source: `q=elementof(cartpow(reals,3))
inputs=q
r=q[3]-2*q[1]+q[2]
outputs=(value=-(q[1]^2+q[2]^2+r^2)/2,grad=[-q[1]+2*r,-q[2]-r,-r],point=q)`,
  };
  const gridAxes = [[-3, 1, 2], [-2, 0.5]];
  const result = runFit(model, { uncertainty: 'grid', indices: [0, 1], gridAxes });
  assert.deepEqual(result.grid.best, [1, 0.5]);
  assert.deepEqual(Array.from(result.grid.deviance), [11.75, 3.75, 6.75, 8, 0, 3]);
  assert.deepEqual(Array.from(result.mode.position), [0, 0, 0]);
  // Numerical Minuit must use the score alone for the nuisance fits too.
  const scoreOnly = { ...model, source: model.source.replace('grad=[-q[1]+2*r,-q[2]-r,-r]', 'grad=[0.0,0.0,0.0]') };
  for (const method of ['migrad', 'minimize', 'simplex']) {
    const fit = runFit(scoreOnly, { uncertainty: 'grid', indices: [0, 1], gridAxes,
      minuit: { method, numerical: true, tolerance: 1e-7 } });
    assert.equal(fit.warning, undefined);
    assert.deepEqual(fit.grid.best, result.grid.best);
    fit.grid.deviance.forEach((v: number, i: number) => assert.ok(Math.abs(v - result.grid.deviance[i]) < 1e-5));
  }
  for (const bad of [[0, 0], [1], [1, NaN], [1, 0], [0, 1.1]]) {
    const invalid = runFit(target, { uncertainty: 'grid', indices: [0, 1], gridAxes: [gridAxes[0], bad] });
    assert.match(invalid.warning, /grid axis/);
    assert.equal(invalid.grid, undefined);
  }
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
  for (const method of ['migrad', 'simplex', 'minimize']) {
    const fit = runFit(positive, { ...opts, minuit: { method, steps: [.1, .2] } });
    assert.equal(fit.mode.converged, false);
    assert.match(fit.mode.status, /open positive/);
  }
});

test('Minuit distinguishes an open endpoint from a nearby interior maximum', () => {
  const positive = { dimension: 1, input: 'q', outputs: target.outputs, domain: { set: 'posreals' } };
  for (const method of ['migrad', 'simplex', 'minimize']) {
    const fit = (value: string, gradient: string) => runFit({ ...positive, source: `q=elementof(cartpow(reals,1))
inputs=q
x=q[1]
outputs=(value=${value},grad=[${gradient}],point=x)` },
    { start: [1], minuit: { method, steps: [undefined] }, uncertainty: 'hesse' });
    for (const result of [fit('-(x^2)', '-2.0*x'), fit('-((x+1.0)^2)/2.0', '-(x+1.0)'), fit('-100.0-x', '-1.0')]) {
      assert.equal(result.mode.converged, false);
      assert.match(result.mode.status, /open positive/);
      assert.equal(result.measure, undefined);
    }
    assert.equal(fit('-((x-0.01)^2)', '-2.0*(x-0.01)').mode.converged, true);
  }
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

test('Minuit fits the prepared score in model coordinates and reports HESSE covariance', async () => {
  const worker = createWorkerHandler();
  for (const numerical of [false, true]) {
    const { result } = await worker.handle({ id: 8, type: 'pointFit', target, options: {
      minuit: { method: 'migrad', numerical, steps: [1, .1], tolerance: 1e-6 }, uncertainty: 'hesse',
    } });
    const { mode, minuit, errors, covariance, correlation } = result;
    assert.ok(mode.converged, mode.status);
    assert.ok(Math.abs(mode.value) < 1e-6);
    assert.ok(Math.abs(mode.position[0] - 1) < .001);
    assert.ok(Math.abs(mode.position[1] - .5) < .001);
    assert.equal(minuit.gradients === 0, numerical);
    assert.equal(minuit.quality, 'accurate');
    assert.ok(Math.abs(errors[0] - Math.SQRT2) < .001);
    assert.ok(Math.abs(covariance[1] + 1) < .001);
    assert.ok(Math.abs(correlation[1] + Math.SQRT1_2) < .001);
    assert.equal(result.measure.fields.x.samples[0], mode.position[0]);
  }
});

test('contour side panels profile the other coordinate and report separate 1σ endpoints', () => {
  // The unbounded form of the target has covariance [[2, -1], [-1, 1]].
  const model = { ...target, domain: { set: 'cartpow', shape: [2], of: { set: 'reals' } } };
  for (const minuit of [undefined, { method: 'migrad', tolerance: 1e-6 }]) {
    const result = runFit(model, { minuit, start: [1, .5], indices: [1, 0],
      uncertainty: 'contour', levels: [0.682689492137], contourProfiles: true });
    assert.equal(result.warning, undefined);
    const [y, x] = result.contourProfiles;
    for (const [panel, center, sd] of [[y, .5, 1], [x, 1, Math.SQRT2]]) {
      assert.ok(Math.abs(panel.lower - center + sd) < 1e-5);
      assert.ok(Math.abs(panel.upper - center - sd) < 1e-5);
      const { curve } = panel;
      assert.ok(Math.abs(curve.y[0] - 16) < 1e-4);
      curve.x.forEach((v: number, i: number) => {
        assert.ok(Math.abs(curve.y[i] - ((v - center) / sd) ** 2) < 1e-5);
      });
    }
    assert.ok(Math.abs(result.contours[0].limit - 2.29575) < 1e-5);
  }
});

test('MINOS and joint contours use distinct likelihood rises and refit nuisance coordinates', () => {
  const options = { minuit: { method: 'minimize', tolerance: 1e-6 }, start: [1, .5], indices: [0, 1] };
  const mass = .3829249225480262;
  const fit = runFit(target, { ...options, uncertainty: 'profiles', mass });
  assert.equal(fit.warning, undefined);
  const [x, y] = fit.profiles;
  assert.ok(Math.abs(y.curve.lower) < 1e-5 && Math.abs(y.curve.upper - 1) < 1e-5);
  assert.ok(Math.abs(x.curve.lower - 1 + Math.SQRT1_2) < 1e-5);
  assert.ok(Math.abs(x.curve.upper - 1 - Math.SQRT1_2) < 1e-5);
  const joint = runFit(target, { ...options, uncertainty: 'contour', levels: [.03, .05] });
  assert.equal(joint.warning, undefined);
  for (const c of joint.contours) {
    assert.deepEqual(c.points.at(-1), c.points[0]);
    for (const [a, b] of c.points) {
      assert.ok(Math.abs((a + b - 1.5) ** 2 + (b - .5) ** 2 + 2 * Math.log1p(-c.mass)) < 1e-5);
    }
  }
});

test('SCAN and SIMPLEX fit without evaluating the gradient and respect fixed parameters', () => {
  const fit = runFit(target, {
    start: [0, .25], fixed: [false, true], uncertainty: 'hesse',
    minuit: { method: 'simplex', scan: true, steps: [1, .1], tolerance: 1e-7 },
  });
  assert.ok(fit.mode.converged, fit.mode.status);
  assert.equal(fit.minuit.gradients, 0);
  assert.ok(Math.abs(fit.mode.position[0] - 1.25) < .001);
  assert.equal(fit.mode.position[1], .25);
  assert.ok(Math.abs(fit.errors[0] - 1) < 1e-5);
  assert.ok(Number.isNaN(fit.errors[1]));
  assert.ok(fit.evaluations > 41);
});
