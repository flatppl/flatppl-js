'use strict';

import type { Problem } from '../fit-types';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { maximize, curvature, precondition } = require('../fit-mode.ts');

// Two independent unit-variance observations of x + y and 2y.
// Thus y = obs₂ / 2 and x = obs₁ − y, with covariance −1/4.
const gaussian: Problem = {
  initial: Float64Array.of(-2, 0),
  lower: Float64Array.of(-Infinity, -Infinity),
  upper: Float64Array.of(Infinity, Infinity),
  valueGrad([x, y]) {
    const r = 3 - x - y, s = 2 - 2 * y;
    return { value: -(r * r + s * s) / 2, grad: [r, r + 2 * s] };
  },
};

test('mode and observed covariance include the correlated nuisance parameter', () => {
  const buffer = new Float64Array(2);
  let calls = 0;
  const problem: Problem = { ...gaussian, valueGrad(q) {
    calls++;
    const { value, grad } = gaussian.valueGrad(q);
    buffer.set(grad);
    return { value, grad: buffer };
  } };
  const mode = maximize(problem);
  assert.ok(mode.converged, mode.status);
  assert.equal(mode.evaluations, calls);
  assert.ok(Math.abs(mode.position[0] - 2) < 1e-6);
  assert.ok(Math.abs(mode.position[1] - 1) < 1e-6);
  assert.ok(Math.abs(mode.value) < 1e-12);
  const { covariance, factor, logDet } = curvature(problem, mode.position);
  assert.ok(Math.abs(logDet - Math.log(4)) < 1e-9);
  for (const [i, v] of [1, 0, 1, 2].entries()) assert.ok(Math.abs(factor[i] - v) < 1e-9);
  for (const [i, v] of [1.25, -0.25, -0.25, 0.25].entries()) {
    assert.ok(Math.abs(covariance[i] - v) < 1e-9);
  }
});

test('a profile keeps nuisance correlations next to a knot and leaves the fixed axis intact', () => {
  const problem: Problem = {
    initial: Float64Array.of(0, 0, 3), lower: Float64Array.of(-1, -1, 3), upper: Float64Array.of(1, 1, 3),
    valueGrad([x, y, z]) {
      assert.equal(z, 3);
      const r = x + 2 * y, slope = Math.sign(r);
      return { value: -(x * x + y * y + x * y) / 2 - Math.abs(r),
        grad: [-x - y / 2 - slope, -y - x / 2 - 2 * slope, 0] };
    },
  };
  const factor = precondition(problem);
  assert.ok(Math.abs(factor[3] - 0.5) < 1e-7);
  assert.equal(factor[8], 1);
  assert.deepEqual([...problem.initial], [0, 0, 3]);
});

test('Fisher scoring takes the exact likelihood step without adding prior information', () => {
  const problem: Problem = { ...gaussian, maxIterations: 1, fisher: () => ({
    dimension: 2, observations: 2,
    forward: ([x, y]) => Float64Array.of(x + y, 2 * y),
    transpose: ([x, y]) => Float64Array.of(x, x + 2 * y),
  }) };
  const mode = maximize(problem);
  assert.ok(mode.converged, mode.status);
  assert.equal(mode.iterations, 1);
  assert.ok(Math.abs(mode.value) < 1e-25);
});

test('an active bound permits a constrained maximum but excludes a Gaussian error estimate', () => {
  const bounded = { ...gaussian, upper: Float64Array.of(1, Infinity) };
  const mode = maximize(bounded);
  assert.ok(mode.converged, mode.status);
  assert.equal(mode.position[0], 1);
  assert.ok(Math.abs(mode.position[1] - 1.2) < 1e-6);
  assert.throws(() => curvature(bounded, mode.position), /bound/);

  const fixed = { ...bounded, lower: Float64Array.of(1, -Infinity) };
  const profile = maximize(fixed);
  assert.ok(profile.converged);
  assert.ok(Math.abs(profile.value + 0.4) < 1e-12);
  const { free, covariance, logDet } = curvature(fixed, profile.position, false);
  assert.deepEqual(free, [1]);
  assert.equal(covariance.length, 0);
  assert.ok(Math.abs(logDet - Math.log(5)) < 1e-9);
});

test('damped Fisher steps can reach a ridge without assigning it a finite covariance', () => {
  const ridge: Problem = { ...gaussian,
    valueGrad: ([x, y]) => ({ value: -(x + y) * (x + y) / 2, grad: [-x - y, -x - y] }),
    fisher: () => ({
      dimension: 2, observations: 1,
      forward: ([x, y]) => Float64Array.of(x + y),
      transpose: ([x]) => Float64Array.of(x, x),
    }),
  };
  const mode = maximize(ridge);
  assert.ok(mode.converged && Math.abs(mode.value) < 1e-12);
  assert.throws(() => curvature(ridge, mode.position));
});

test('a nonfinite trial backtracks, and a cap or invalid start cannot certify convergence', () => {
  const rate: Problem = {
    initial: Float64Array.of(0), lower: Float64Array.of(-Infinity), upper: Float64Array.of(Infinity),
    valueGrad: ([x]) => x > 4 ? { value: -Infinity, grad: [NaN] }
      : { value: 10 * x - Math.exp(x), grad: [10 - Math.exp(x)] },
  };
  const mode = maximize(rate);
  assert.ok(mode.converged && Math.abs(mode.position[0] - Math.log(10)) < 1e-7);
  assert.ok(!maximize({ ...rate, maxIterations: 1 }).converged);
  assert.ok(!maximize({ ...rate, initial: Float64Array.of(5) }).converged);
});

test('the metric resolves small raw gradients and narrow positive supports', () => {
  const scale = 1e9;
  const wide: Problem = {
    initial: Float64Array.of(0), lower: Float64Array.of(-Infinity), upper: Float64Array.of(Infinity),
    valueGrad: ([x]) => ({ value: -0.5 * (x / scale - 1) ** 2, grad: [(1 - x / scale) / scale] }),
  };
  const mode = maximize(wide);
  assert.ok(mode.converged && Math.abs(mode.position[0] / scale - 1) < 1e-6);
  const gamma: Problem = {
    initial: Float64Array.of(1e-8), lower: Float64Array.of(0), upper: Float64Array.of(Infinity),
    valueGrad: ([x]) => ({ value: Math.log(x) - 1e8 * x, grad: [1 / x - 1e8] }),
  };
  assert.ok(Math.abs(curvature(gamma, gamma.initial).covariance[0] / 1e-16 - 1) < 1e-8);
});

test('a kink can converge by repeated small steps despite nonzero one-sided slopes', () => {
  const mode = maximize({
    initial: Float64Array.of(0), lower: Float64Array.of(-Infinity), upper: Float64Array.of(Infinity),
    valueGrad: ([x]: Float64Array) => ({ value: -10000 - Math.abs(x - 0.314), grad: [x < 0.314 ? 1 : -1] }),
  });
  assert.ok(mode.converged && Math.abs(mode.position[0] - 0.314) < 1e-8);
  assert.match(mode.status, /step size/);
});

test('a symmetric minimum is not a mode and a flat maximum has no Gaussian error', () => {
  const x: Problem = {
    initial: Float64Array.of(0), lower: Float64Array.of(-Infinity), upper: Float64Array.of(Infinity),
    valueGrad: ([t]) => ({ value: -0.5 * (t * t - 1) ** 2, grad: [2 * t * (1 - t * t)] }),
  };
  assert.equal(maximize(x).converged, false);
  x.valueGrad = ([t]) => ({ value: -0.5 * t ** 4, grad: [-2 * t ** 3] });
  assert.throws(() => curvature(x, x.initial), /unstable/);
  x.valueGrad = ([t]) => ({ value: -Math.abs(t), grad: [-Math.sign(t)] });
  assert.throws(() => curvature(x, x.initial), /unstable/);
});
