'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { samplePathfinder } = require('../pathfinder.ts');
const { stateFromKey } = require('../rng.ts');
const { makePhiloxPrngAdapter } = require('../sampler.ts');

function seeded() { return makePhiloxPrngAdapter(stateFromKey(73, 121)); }

test('Pathfinder recovers the covariance and mean of a correlated Gaussian', () => {
  const mean = [1.25, -2.5];
  const covariance = [[2, 1.2], [1.2, 1]];
  const determinant = 2 - 1.2 ** 2;
  const target = { value: 0, grad: new Float64Array(2) };
  function valueGrad(q: Float64Array) {
    const x = q[0] - mean[0], y = q[1] - mean[1];
    target.grad[0] = -(x - 1.2 * y) / determinant;
    target.grad[1] = -(2 * y - 1.2 * x) / determinant;
    target.value = 0.5 * (x * target.grad[0] + y * target.grad[1] - Math.log(determinant)) - Math.log(2 * Math.PI);
    return target;
  }
  const n = 4096;
  const { draws, diagnostics } = samplePathfinder(valueGrad, [-3, 2], seeded(), { draws: n, historySize: 2 });
  assert.equal(draws.length, n);
  assert.ok(diagnostics.selectedIteration > 2); // the selected fit uses a truncated history
  assert.ok(Math.abs(diagnostics.elbo) < 0.01); // the normalized target has log evidence zero
  const empirical = [0, 0];
  for (const q of draws) for (let i = 0; i < 2; i++) empirical[i] += q[i] / n;
  for (let i = 0; i < 2; i++) {
    const meanSE = Math.sqrt(covariance[i][i] / n);
    assert.ok(Math.abs(empirical[i] - mean[i]) < 5 * meanSE);
    assert.ok(Math.abs(diagnostics.mean[i] - mean[i]) < meanSE);
    for (let j = 0; j <= i; j++) {
      let sum = 0;
      for (const q of draws) sum += (q[i] - empirical[i]) * (q[j] - empirical[j]);
      const covarianceSE = Math.sqrt((covariance[i][i] * covariance[j][j] + covariance[i][j] ** 2) / (n - 1));
      assert.ok(Math.abs(sum / (n - 1) - covariance[i][j]) < 5 * covarianceSE);
    }
  }
});

test('one off-mode secant of a spherical Gaussian recovers all dimensions and its log evidence', () => {
  const mean = Float64Array.from({ length: 512 }, (_, i) => i % 5 - 2);
  const variance = 16, logEvidence = 3.25;
  function valueGrad(q: Float64Array) {
    let value = logEvidence - 0.5 * q.length * Math.log(2 * Math.PI * variance);
    const grad = q.map((x, i) => (mean[i] - x) / variance);
    for (let i = 0; i < q.length; i++) value += (q[i] - mean[i]) * grad[i] / 2;
    return { value, grad };
  }
  const start = mean.map(x => x + 1);
  const fit = samplePathfinder(valueGrad, start, seeded(), { draws: 2, maxIterations: 1, elboDraws: 3 });
  assert.ok(fit.diagnostics.mean.every((x: number, i: number) => Math.abs(x - mean[i]) < 1e-12));
  assert.ok(Math.abs(fit.diagnostics.elbo - logEvidence) < 1e-10);
});

test('ELBO selection can prefer an earlier step and returns fresh reproducible draws', () => {
  const evaluated = new Set<number>();
  const grad = (x: number) => -x / Math.hypot(1, x);
  function valueGrad(q: Float64Array) {
    evaluated.add(q[0]);
    return { value: -Math.hypot(1, q[0]), grad: [grad(q[0])] };
  }
  const fit = samplePathfinder(valueGrad, [1], seeded(), { draws: 6, elboDraws: 256 });
  assert.ok(fit.diagnostics.iterations > 1);
  assert.equal(fit.diagnostics.selectedIteration, 1);
  const first = 1 + grad(1);
  const firstVariance = (first - 1) / (grad(1) - grad(first));
  assert.ok(Math.abs(fit.diagnostics.mean[0] - (first + firstVariance * grad(first))) < 1e-14);
  for (const q of fit.draws) assert.ok(!evaluated.has(q[0]));
  const replay = samplePathfinder(valueGrad, [1], seeded(), { draws: 2, elboDraws: 256 });
  assert.deepEqual(replay.diagnostics, fit.diagnostics);
  assert.deepEqual(replay.draws, fit.draws.slice(0, 2));
});

test('a Gaussian with draws outside target support has a negative-infinite estimated ELBO', () => {
  function valueGrad([x]: Float64Array) {
    if (Math.abs(x) < 0.25) return { value: -0.5 * x * x, grad: [-x] };
    return { value: -Infinity, grad: [NaN] };
  }
  assert.throws(() => samplePathfinder(valueGrad, [0.03], seeded(), { draws: 10 }), /no Gaussian with a finite estimated ELBO/);
});
