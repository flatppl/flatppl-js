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

test('Pathfinder escapes an exponential tail instead of returning a collapsed Gaussian', () => {
  // The log chart of an Exponential(1) variable: a large finite score must
  // not send the first gradient step thousands of units into the opposite tail.
  const target = ([q]: Float64Array) => ({ value: q - Math.exp(q), grad: [1 - Math.exp(q)] });
  for (const start of [30, 60]) {
    const fit = samplePathfinder(target, [start], seeded(), { draws: 4096 });
    const mean = fit.draws.reduce((sum: number, q: Float64Array) => sum + q[0] / fit.draws.length, 0);
    const variance = fit.draws.reduce((sum: number, q: Float64Array) => sum + (q[0] - mean) ** 2 / (fit.draws.length - 1), 0);
    // This is a Gaussian approximation, not the exact asymmetric log-Exponential law.
    assert.ok(Math.abs(mean) < 1);
    assert.ok(variance > 0.5 && variance < 2);
  }
});

test('ELBO recovery keeps local precision after a distant Gaussian start and deterministic score shifts', () => {
  const logEvidence = 3.25, variance = 4;
  for (const shift of [-1e6, 0, 1e6]) {
    const target = ([q]: Float64Array) => ({
      value: logEvidence + shift - 0.5 * (q * q / variance + Math.log(2 * Math.PI * variance)),
      grad: [-q / variance],
    });
    const fit = samplePathfinder(target, [1e10], seeded(), { draws: 2 });
    assert.ok(Math.abs(fit.diagnostics.elbo - shift - logEvidence) < 1e-8);
    assert.ok(Math.abs(fit.diagnostics.mean[0]) < 1e-8);
  }
});

test('the first line-search trial preserves a tiny nonstationary gradient', () => {
  const target = ([q]: Float64Array) => ({ value: -0.5 * q * q, grad: [-q] });
  const fit = samplePathfinder(target, [1e-18], seeded(), { draws: 2, maxIterations: 1, elboDraws: 3 });
  assert.equal(fit.diagnostics.mean[0], 0);
  assert.ok(Math.abs(fit.diagnostics.elbo - 0.5 * Math.log(2 * Math.PI)) < 1e-14);
});

test('a large negative terminal slope does not turn a positive step gain into convergence', () => {
  // Reflected Gamma(2,50), with mode b-.02. The unit first trial nearly
  // touches b: its score improves by 15.6 while its outgoing slope is -9e14.
  const b = 1 + 1e-15;
  const target = ([x]: Float64Array) => ({
    value: x < b ? 50 * x + Math.log(b - x) : -Infinity,
    grad: [x < b ? 50 - 1 / (b - x) : NaN],
  });
  const fit = samplePathfinder(target, [0], seeded(), { draws: 2 });
  assert.ok(target(Float64Array.from(fit.diagnostics.mean)).value > 44);
});

test('a bounded initial trial still brackets a Gaussian with a large coordinate offset', () => {
  const mean = 1e16, variance = 1e8, n = 1024;
  const target = ([q]: Float64Array) => ({ value: -0.5 * (q - mean) ** 2 / variance, grad: [(mean - q) / variance] });
  const fit = samplePathfinder(target, [0], seeded(), { draws: n, maxIterations: 1 });
  assert.ok(Math.abs(fit.diagnostics.mean[0] - mean) <= 16);
  const secondMoment = fit.draws.reduce((sum: number, q: Float64Array) => sum + (q[0] - mean) ** 2 / n, 0);
  assert.ok(Math.abs(secondMoment / variance - 1) < 5 * Math.sqrt(2 / n));
});
